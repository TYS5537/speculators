import torch


class TransformTensors:
    def __init__(self, std=0.05, tensors=("hidden_states",)):
        self.tensors = tensors
        self.std = std

    def __call__(self, data):
        for tensor in self.tensors:
            data[tensor] = self.transform(data[tensor])
        return data

    def transform(self, tensor: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Subclasses must implement this method")


class AddGaussianNoise(TransformTensors):
    def transform(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + torch.randn_like(tensor) * self.std


class AddUniformNoise(TransformTensors):
    def __call__(self, data):
        data = super().__call__(data)
        skipped = data.pop("_noise_tail_rows", 0)
        if skipped:
            # Before prefix decoding, this worker drew noise for the entire
            # aligned row before collation. Keep the next sample's RNG stream.
            hidden = data["hidden_states"]
            remaining = skipped * hidden.shape[1]
            scratch = hidden.new_empty(min(remaining, 1 << 20))
            while remaining > 0:
                scratch[:remaining].uniform_()
                remaining -= scratch.numel()
        return data

    def transform(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + 2 * (torch.rand_like(tensor) - 0.5) * self.std
