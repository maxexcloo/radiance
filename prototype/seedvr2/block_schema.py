"""The pinned 3B NaDiT has ten multimodal blocks followed by 22 with shared parameters."""
BLOCKS = range(32)


def parameter_streams(index):
    return ("vid", "txt") if index < 10 else ("all",)
