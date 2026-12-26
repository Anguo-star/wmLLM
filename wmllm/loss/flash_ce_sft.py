"""Swift token CE using the installed FlashAttention kernel for large vocabularies."""

from swift.loss.causal_lm import CustomCrossEntropyLoss
from swift.loss.mapping import loss_map
from torch.nn.functional import pad


class FlashCrossEntropy(CustomCrossEntropyLoss):
    """Keep the standard shifted labels and the trainer's accumulation-wide denominator."""

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs):
        if (self.trainer.template.sequence_parallel_size > 1 or loss_scale is not None
                or not outputs.logits.is_cuda):
            return super().__call__(outputs, labels, num_items_in_batch=num_items_in_batch, loss_scale=loss_scale)

        from flash_attn.losses.cross_entropy import CrossEntropyLoss

        logits = outputs.logits
        targets = pad(labels[..., 1:], (0, 1), value=-100).reshape(-1)
        # Do not overwrite the logits. Swift still reads them for token accuracy.
        ce = CrossEntropyLoss(reduction="sum", ignore_index=-100, inplace_backward=False)
        total = ce(logits.reshape(-1, logits.size(-1)), targets)
        count = (targets != -100).sum() if num_items_in_batch is None else num_items_in_batch
        return total / count


loss_map["flash_ce"] = FlashCrossEntropy
