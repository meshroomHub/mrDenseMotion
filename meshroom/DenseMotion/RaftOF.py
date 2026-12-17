__version__ = "2.1"

from meshroom.core import desc
from meshroom.core.utils import VERBOSE_LEVEL
from pyalicevision import parallelization as avpar


class RaftOFBlockSize(desc.Parallelization):
    def getSizes(self, node):
        import math

        size = node.size
        if node.attribute('blockSize').value:
            nbBlocks = int(math.ceil(float(size) / float(node.attribute('blockSize').value)))
            return node.attribute('blockSize').value, size, nbBlocks
        else:
            return size, size, 1


class RaftOF(desc.Node):
    category = "Image/Optical Flow"
    documentation = """This node computes an optical flow from a monocular image sequence.
                    The deep model RAFT is used."""
    
    gpu = desc.Level.INTENSIVE

    size = avpar.DynamicViewsSize("inputImages")
    parallelization = RaftOFBlockSize()

    inputs = [
        desc.File(
            name="inputImages",
            label="Input Images",
            description="sfmData filepath",
            value="",
        ),
        desc.File(
            name="modelPath",
            label="Model Path",
            description="Weights file for the deep model.",
            value="${RAFT_OPTICALFLOW_MODEL_PATH}",
        ),
        desc.IntParam(
            name="maxImageSize",
            label="Max Image Size",
            value=1024,
            description="Maximum size for the largest image dimension.",
            range=(256, 8192, 8),
        ),
        desc.IntParam(
            name="IterationNumber",
            label="Iteration Number",
            value=20,
            description="Number of iterations.",
            range=(1, 50, 1),
        ),
        desc.BoolParam(
            name="computeBackward",
            label="Compute Backward Flow",
            description="Also compute the backward flow (frame t+1 to frame t), written as <FILESTEM>_bw.exr for frame t+1.",
            value=False,
        ),
        desc.IntParam(
            name="blockSize",
            label="Block Size",
            value=50,
            description="Sets the number of images to process in one chunk. If set to 0, all images are processed at once.",
            range=(0, 1000, 1),
        ),
        desc.ChoiceParam(
            name="verboseLevel",
            label="Verbose Level",
            description="Verbosity level (fatal, error, warning, info, debug, trace).",
            values=VERBOSE_LEVEL,
            value="info",
        ),
    ]

    outputs = [
        desc.File(
            name='output',
            label='Output Folder',
            description="Output folder containing the flow saved as exr images.",
            value="{nodeCacheFolder}",
        ),
        desc.File(
            name="OpticalFlowUp",
            label="Optical Flow Up",
            description="Upscaled optical flow images",
            semantic="image",
            value=lambda attr: "{nodeCacheFolder}/<FILESTEM>_fw.exr",
        ),
        desc.File(
            name="OpticalFlowBackward",
            label="Optical Flow Backward",
            description="Backward optical flow images (frame t to frame t-1).",
            semantic="image",
            value=lambda attr: "{nodeCacheFolder}/<FILESTEM>_bw.exr",
            enabled=lambda node: node.computeBackward.value,
        ),
    ]

    def processChunk(self, chunk):
        from raft import RAFT
        from utils.utils import InputPadder
        import argparse
        import torch
        from img_proc import image
        import os
        import numpy as np
        from pathlib import Path
        import OpenImageIO as oiio
        from img_proc.sfmData import get_image_paths_list
        try:
            chunk.logManager.start(chunk.node.verboseLevel.value)
            if not chunk.node.inputImages.value:
                chunk.logger.warning('No input folder given.')

            frameStop = chunk.range.end if chunk.range.iteration == chunk.range.fullSize-1 else chunk.range.end + 1

            chunk_image_paths_full = get_image_paths_list(chunk.node.inputImages.value)
            if not chunk_image_paths_full:
                raise FileNotFoundError(f'No image files found in {chunk.node.inputImages.value}')
            chunk_image_paths = chunk_image_paths_full[chunk.range.start:frameStop]

            parser = argparse.ArgumentParser()
            parser.add_argument('--model', help="restore checkpoint")
            parser.add_argument('--small', action='store_true', help='use small model')
            parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
            parser.add_argument('--alternate_corr', action='store_true', help='use efficent correlation implementation')
            args = parser.parse_args(['--model=' + chunk.node.modelPath.evalValue])

            model = torch.nn.DataParallel(RAFT(args))
            model.load_state_dict(torch.load(args.model))

            model = model.module
            DEVICE = 'cuda'
            model.to(DEVICE)
            model.eval()

            # computation
            chunk.logger.info(f'Starting computation on chunk {chunk.range.iteration + 1}/{chunk.range.fullSize // chunk.range.blockSize + int(chunk.range.fullSize != chunk.range.blockSize)}...')

            for idx, path in enumerate(chunk_image_paths):
                if idx < len(chunk_image_paths) - 1:
                    with torch.no_grad():
                        image1, h_ori, w_ori, pixelAspectRatio, orientation = image.loadImage(str(chunk_image_paths[idx]), True)
                        image2, h_ori, w_ori, pixelAspectRatio, orientation = image.loadImage(str(chunk_image_paths[idx + 1]), True)

                        scale = 1.0
                        if max(h_ori, w_ori) > chunk.node.maxImageSize.value:
                            maxDim = float(max(h_ori, w_ori))
                            scale = float(chunk.node.maxImageSize.value) / maxDim
                            h_tgt = int(h_ori * scale)
                            w_tgt = int(w_ori * scale)
                            chnb = image1.shape[2]

                            oiio_image1_buf = oiio.ImageBuf(image1)
                            oiio_image1_buf = oiio.ImageBufAlgo.resize(oiio_image1_buf, roi=oiio.ROI(0, w_tgt, 0, h_tgt, 0, 1, 0, chnb+1))
                            image1 = oiio_image1_buf.get_pixels(format=oiio.FLOAT)
                            oiio_image2_buf = oiio.ImageBuf(image2)
                            oiio_image2_buf = oiio.ImageBufAlgo.resize(oiio_image2_buf, roi=oiio.ROI(0, w_tgt, 0, h_tgt, 0, 1, 0, chnb+1))
                            image2 = oiio_image2_buf.get_pixels(format=oiio.FLOAT)

                        image1 = torch.from_numpy(255.0*image1).permute(2,0,1).float().unsqueeze(0)
                        image2 = torch.from_numpy(255.0*image2).permute(2,0,1).float().unsqueeze(0)
                        image1 = image1.to(DEVICE)
                        image2 = image2.to(DEVICE)

                        padder = InputPadder(image2.shape)
                        image1, image2 = padder.pad(image1, image2)

                        flow_low, flow_up = model(image1, image2, iters=chunk.node.IterationNumber.value, test_mode=True)
                        flow_up = padder.unpad(flow_up)
                        flow_up = flow_up[0].permute(1,2,0).cpu().numpy()
                        flow_up_out = flow_up.copy() / scale
                        flow_low = padder.unpad(flow_low)
                        flow_low = flow_low[0].permute(1,2,0).cpu().numpy()
                        flow_low_out = flow_low.copy() / scale

                        h,w,_ = flow_up_out.shape
                        nc = np.zeros((h,w,1), dtype=flow_up_out.dtype)
                        flow_up_out = np.concatenate((flow_up_out,nc), axis=2)
                        h,w,_ = flow_low_out.shape
                        nc = np.zeros((h,w,1), dtype=flow_low_out.dtype)
                        flow_low_out = np.concatenate((flow_low_out,nc), axis=2)

                        outputDirPath = Path(chunk.node.output.value)
                        image_stem = Path(chunk_image_paths[idx]).stem
                        ofup_file_name = image_stem + "_fw.exr"

                        image.writeImage(str(outputDirPath / ofup_file_name), flow_up_out, h_ori, w_ori, orientation, pixelAspectRatio)

                        # Last image of the sequence has no successor: write a black forward flow
                        if chunk.range.start + idx + 1 == len(chunk_image_paths_full) - 1:
                            last_fw_file_name = Path(chunk_image_paths[idx + 1]).stem + "_fw.exr"
                            image.writeImage(str(outputDirPath / last_fw_file_name), np.zeros_like(flow_up_out), h_ori, w_ori, orientation, pixelAspectRatio)

                        if chunk.node.computeBackward.value:
                            _, flow_bw = model(image2, image1, iters=chunk.node.IterationNumber.value, test_mode=True)
                            flow_bw = padder.unpad(flow_bw)[0].permute(1,2,0).contiguous().cpu().numpy() / scale
                            flow_bw = np.concatenate((flow_bw, np.zeros_like(flow_bw[:,:,:1])), axis=2)
                            bw_file_name = Path(chunk_image_paths[idx + 1]).stem + "_bw.exr"
                            image.writeImage(str(outputDirPath / bw_file_name), flow_bw, h_ori, w_ori, orientation, pixelAspectRatio)

                            # First image of the sequence has no predecessor: write a black backward flow
                            if chunk.range.start + idx == 0:
                                first_bw_file_name = Path(chunk_image_paths[idx]).stem + "_bw.exr"
                                image.writeImage(str(outputDirPath / first_bw_file_name), np.zeros_like(flow_bw), h_ori, w_ori, orientation, pixelAspectRatio)
            
            chunk.logger.info('RaftOF end')
        finally:
            chunk.logManager.end()
