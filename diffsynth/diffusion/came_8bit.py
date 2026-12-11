from typing import Any, Callable, Iterable

import torch


class CAME8Bit(torch.optim.Optimizer):

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float | None = None,
        eps: tuple[float, float] = (1e-30, 1e-16),
        clip_threshold: float = 1.0,
        betas: tuple[float, float, float] = (0.9, 0.999, 0.9999),
        weight_decay: float = 0.0,
        block_size: int = 2048,
        min_8bit_size: int = 16384,
    ) -> None:
        assert lr > 0.0
        assert all([0.0 <= beta <= 1.0 for beta in betas])

        defaults = dict(
            lr=lr,
            eps=eps,
            clip_threshold=clip_threshold,
            betas=betas,
            weight_decay=weight_decay,
            block_size=block_size,
            min_8bit_size=min_8bit_size,
        )
        super().__init__(params, defaults)

    def _should_use_8bit(self, param_shape: torch.Size) -> bool:
        if len(param_shape) == 2:
            return param_shape[0] * param_shape[1] > self.defaults['min_8bit_size']
        elif len(param_shape) == 4 and param_shape[2] == 1 and param_shape[3] == 1:
            return param_shape[0] * param_shape[1] > self.defaults['min_8bit_size']
        return False

    def _quantize_state(self, state_tensor: torch.Tensor, block_size: int = 2048):
        if state_tensor.numel() <= 1:
            return state_tensor

        quantized_chunks = []
        for chunk in state_tensor.split(block_size):
            chunk_min = chunk.min()
            chunk_max = chunk.max()
            scale = (chunk_max - chunk_min) / 255

            quantized_chunk = ((chunk - chunk_min) / scale).round().byte()
            quantized_chunks.append({'data': quantized_chunk, 'scale': scale, 'min': chunk_min})
        return quantized_chunks

    def _dequantize_state(self, quantized_chunks):
        if not isinstance(quantized_chunks, list):
            return quantized_chunks

        chunks = []
        for chunk_dict in quantized_chunks:
            chunk = chunk_dict['data'].float() * chunk_dict['scale'] + chunk_dict['min']
            chunks.append(chunk)
        return torch.cat(chunks)

    def _dequantize_state_first_step(self, quantized_chunks):
        if not isinstance(quantized_chunks, list):
            return quantized_chunks

        dequantized_chunks = []
        for chunk_dict in quantized_chunks:
            chunk = chunk_dict['data'].float() * chunk_dict['scale'] + chunk_dict['min']
            dequantized_chunks.append(chunk)
            del chunk_dict['data']
            torch.cuda.empty_cache()

        result = torch.cat(dequantized_chunks)

        del dequantized_chunks
        torch.cuda.empty_cache()

        return result

    def _get_options(self, param_shape: torch.Size) -> tuple[bool, str]:
        if len(param_shape) == 4:
            if param_shape[2] == 1 and param_shape[3] == 1:
                return True, '1x1_conv'
            else:
                return False, 'conv'
        elif len(param_shape) == 2:
            return True, 'linear'
        return False, 'other'

    def _rms(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.norm(2) / (tensor.numel() ** 0.5)

    def _approx_sq_grad(self, exp_avg_sq_row: torch.Tensor, exp_avg_sq_col: torch.Tensor) -> torch.Tensor:
        r_factor = (exp_avg_sq_row / exp_avg_sq_row.mean(dim=-1, keepdim=True)).rsqrt_().unsqueeze(-1)
        c_factor = exp_avg_sq_col.unsqueeze(-2).rsqrt()
        return torch.mul(r_factor, c_factor)

    def step(self, closure: Callable[[], torch.Tensor] | None = None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data
                if grad.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.float()
                if grad.is_sparse:
                    raise RuntimeError('CAME8bit does not support sparse gradients.')

                state = self.state[p]
                grad_shape = grad.shape
                factored, layer_type = self._get_options(grad_shape)

                use_8bit = self._should_use_8bit(grad_shape)

                if len(state) == 0:
                    state['step'] = 0
                    if use_8bit:
                        state['exp_avg'] = self._quantize_state(torch.zeros_like(grad), group['block_size'])
                    else:
                        state['exp_avg'] = torch.zeros_like(grad)

                    if factored:
                        if layer_type == '1x1_conv' or layer_type == 'linear':
                            if isinstance(grad, torch.distributed.tensor.DTensor):
                                kwargs = dict(dtype=grad.dtype, device_mesh=grad.device_mesh, placements=grad.placements)
                                state['exp_avg_sq_row'] = torch.distributed.tensor.zeros(grad_shape[0], **kwargs)
                                state['exp_avg_sq_col'] = torch.distributed.tensor.zeros(grad_shape[1], **kwargs)
                                state['exp_avg_res_row'] = torch.distributed.tensor.zeros(grad_shape[0], **kwargs)
                                state['exp_avg_res_col'] = torch.distributed.tensor.zeros(grad_shape[1], **kwargs)
                            else:
                                state['exp_avg_sq_row'] = torch.zeros(grad_shape[0]).type_as(grad)
                                state['exp_avg_sq_col'] = torch.zeros(grad_shape[1]).type_as(grad)
                                state['exp_avg_res_row'] = torch.zeros(grad_shape[0]).type_as(grad)
                                state['exp_avg_res_col'] = torch.zeros(grad_shape[1]).type_as(grad)
                        else:
                            if use_8bit:
                                state['exp_avg_sq'] = self._quantize_state(torch.zeros_like(grad), group['block_size'])
                            else:
                                state['exp_avg_sq'] = torch.zeros_like(grad)
                    else:
                        if use_8bit:
                            state['exp_avg_sq'] = self._quantize_state(torch.zeros_like(grad), group['block_size'])
                        else:
                            state['exp_avg_sq'] = torch.zeros_like(grad)
                    state['RMS'] = 0

                state['step'] += 1
                state['RMS'] = self._rms(p.data)

                exp_avg = self._dequantize_state(state['exp_avg']) if use_8bit else state['exp_avg']

                update = (grad**2) + group['eps'][0]
                if factored:
                    exp_avg_sq_row = state['exp_avg_sq_row']
                    exp_avg_sq_col = state['exp_avg_sq_col']

                    if layer_type == '1x1_conv' or layer_type == 'linear':
                        if len(grad_shape) == 4:
                            update_reshaped = update.squeeze(-1).squeeze(-1)
                        else:
                            update_reshaped = update

                        exp_avg_sq_row.mul_(group['betas'][1]).add_(update_reshaped.mean(dim=1), alpha=1.0 - group['betas'][1])
                        exp_avg_sq_col.mul_(group['betas'][1]).add_(update_reshaped.mean(dim=0), alpha=1.0 - group['betas'][1])

                    update = self._approx_sq_grad(exp_avg_sq_row, exp_avg_sq_col)
                    if layer_type == '1x1_conv':
                        update = update.view(grad_shape[0], grad_shape[1], 1, 1)
                    update.mul_(grad)
                else:
                    exp_avg_sq = self._dequantize_state(state['exp_avg_sq']) if use_8bit else state['exp_avg_sq']
                    exp_avg_sq.mul_(group['betas'][1]).add_(update, alpha=1.0 - group['betas'][1])
                    if use_8bit:
                        state['exp_avg_sq'] = self._quantize_state(exp_avg_sq, group['block_size'])
                    else:
                        state['exp_avg_sq'] = exp_avg_sq
                    update = exp_avg_sq.rsqrt().mul_(grad)

                update.div_((self._rms(update) / group['clip_threshold']).clamp_(min=1.0))

                exp_avg.mul_(group['betas'][0]).add_(update, alpha=1 - group['betas'][0])

                if use_8bit:
                    state['exp_avg'] = self._quantize_state(exp_avg, group['block_size'])
                else:
                    state['exp_avg'] = exp_avg

                res = (update - exp_avg) ** 2 + group['eps'][1]

                if factored:
                    exp_avg_res_row = state['exp_avg_res_row']
                    exp_avg_res_col = state['exp_avg_res_col']

                    if layer_type == '1x1_conv' or layer_type == 'linear':
                        if len(grad_shape) == 4:
                            res_reshaped = res.squeeze(-1).squeeze(-1)
                        else:
                            res_reshaped = res

                        exp_avg_res_row.mul_(group['betas'][2]).add_(res_reshaped.mean(dim=1), alpha=1.0 - group['betas'][2])
                        exp_avg_res_col.mul_(group['betas'][2]).add_(res_reshaped.mean(dim=0), alpha=1.0 - group['betas'][2])

                    res_approx = self._approx_sq_grad(exp_avg_res_row, exp_avg_res_col)
                    if layer_type == '1x1_conv':
                        res_approx = res_approx.view(grad_shape[0], grad_shape[1], 1, 1)
                    update = res_approx.mul_(exp_avg)
                else:
                    update = exp_avg.clone()

                if group['weight_decay'] != 0:
                    p.data.add_(p.data, alpha=-group['weight_decay'] * group['lr'])

                update.mul_(group['lr'])
                p.data.add_(-update)

        return loss

    def load_state_dict(self, state_dict: dict[str, Any]):
        super().load_state_dict(state_dict)

        for state in self.state.values():
            for key in [
                'exp_avg',
                'exp_avg_sq',
                'exp_avg_sq_row',
                'exp_avg_sq_col',
                'exp_avg_res_row',
                'exp_avg_res_col',
            ]:
                if key in state:
                    if isinstance(state[key], list):
                        state[key] = [
                            {
                                'data': exp['data'].byte(),
                                'scale': exp['scale'],
                                'min': exp['min'],
                            }
                            for exp in state[key]
                        ]
                    elif isinstance(state[key], torch.Tensor):
                        state[key] = state[key].float()

        del state_dict
        torch.cuda.empty_cache()
