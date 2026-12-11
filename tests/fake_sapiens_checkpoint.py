"""Writes a stand-in for the Sapiens segmentation checkpoint, for the tests of the scripts that run Sapiens.

The stand-in is a torch.export'ed module with Sapiens' segmentation I/O (28 Goliath classes), saved like the .pt2. It
labels red pixels Hair and everything else Background. Like the real sapiens_1b seg .pt2, it declares a dynamic batch
dimension (2..32).
"""
HAIR = 4  # Goliath class index of Hair


def export_fake_checkpoint(path):
    import torch

    class RedIsHair(torch.nn.Module):
        def forward(self, x):
            red = torch.nn.functional.avg_pool2d(x[:, :1], 4)
            others = torch.zeros_like(red).expand(-1, 27, -1, -1)
            # Channel order: Background, Apparel, Face_Neck, ... ; put "red" at Hair.
            return torch.cat([others[:, :HAIR], red, others[:, HAIR:]], dim=1)

    example = (torch.zeros(2, 3, 64, 48),)
    batch = {0: torch.export.Dim("batch", min=2, max=32)}
    exported = torch.export.export(RedIsHair(), example, dynamic_shapes=(batch,))
    torch.export.save(exported, str(path))
