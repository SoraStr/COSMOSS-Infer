"""H10 uses one fixed H9-A controller architecture and varies only the loss."""

from moss_h9_model import Controller as _Controller

TAGS = ["H10-0", "H10-raw", "H10-ref", "H10-joint"]


class Controller(_Controller):
    def __init__(self, tag):
        if tag not in TAGS:
            raise ValueError(tag)
        # H9-A is bidirectional token context with no privileged object labels.
        super().__init__("H9-A")
        self.tag = tag
