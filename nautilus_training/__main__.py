import os

os.environ["RAY_TRAIN_V2_ENABLED"] = "1"

from .cli import main

if __name__ == "__main__":
    main()
