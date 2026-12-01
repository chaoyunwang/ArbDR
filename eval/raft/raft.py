"""
RAFT optical flow ONNX wrapper (OpenCV DNN with automatic onnxruntime fallback).
"""

import cv2 as cv
import numpy as np


class Raft:
    def __init__(self, modelPath: str) -> None:
        self._modelPath = modelPath
        self.input_shape = [360, 480]  # (H, W)
        self.input_height = self.input_shape[0]
        self.input_width = self.input_shape[1]
        self._use_ort = False
        self.ort_session = None
        self.model = None

        try:
            self.model = cv.dnn.readNet(self._modelPath)
            self.input_names = ["0", "1"]
            self.first_input_name = self.input_names[0]
            self.second_input_name = self.input_names[1]
        except Exception:
            self._init_ort()

    def _init_ort(self) -> None:
        from pathlib import Path
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.ort_session = ort.InferenceSession(Path(self._modelPath).read_bytes(), providers=providers)
        inputs = self.ort_session.get_inputs()
        self.ort_in0 = inputs[0].name
        self.ort_in1 = inputs[1].name
        self._use_ort = True

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        img_input = cv.resize(image, (self.input_width, self.input_height))
        img_input = img_input.transpose(2, 0, 1)[np.newaxis, :, :, :]
        return img_input.astype(np.float32)

    def infer(self, image1: np.ndarray, image2: np.ndarray) -> np.ndarray:
        input_1 = self._preprocess(image1)
        input_2 = self._preprocess(image2)

        if not self._use_ort:
            try:
                self.model.setInput(input_1, self.first_input_name)
                self.model.setInput(input_2, self.second_input_name)
                layer_names = self.model.getLayerNames()
                outputlayers = [layer_names[i - 1] for i in self.model.getUnconnectedOutLayers()]
                output = self.model.forward(outputlayers)
                return output[1][0].transpose(1, 2, 0)
            except Exception:
                self._init_ort()

        outputs = self.ort_session.run(None, {self.ort_in0: input_1, self.ort_in1: input_2})
        # Second output (or 2-channel flow tensor) matches OpenCV Zoo RAFT export
        flow_tensor = outputs[1] if len(outputs) > 1 else outputs[0]
        return flow_tensor[0].transpose(1, 2, 0)
