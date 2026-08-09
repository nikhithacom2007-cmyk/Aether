from pathlib import Path
from PIL import Image


ROOT = Path("datasets/processed")


def check_split(split):

    total = 0
    valid = 0
    invalid = []

    for image_path in (ROOT / split).rglob("*"):

        if not image_path.is_file():
            continue

        total += 1

        try:

            with Image.open(image_path) as image:

                image.verify()

            valid += 1

        except Exception as error:

            invalid.append(
                (str(image_path), str(error))
            )

    print(f"\n========== {split.upper()} ==========")

    print("Total files :", total)
    print("Valid images:", valid)
    print("Invalid images:", len(invalid))

    if invalid:

        print("\nInvalid files:")

        for path, error in invalid:

            print(
                f"{path} -> {error}"
            )


check_split("train")
check_split("validation")
check_split("test")