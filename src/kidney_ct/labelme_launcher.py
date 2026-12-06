"""Load Windows ONNX Runtime before Qt so LabelMe can load its optional AI panel."""

import onnxruntime  # noqa: F401

from labelme.__main__ import main


if __name__ == "__main__":
    main()
