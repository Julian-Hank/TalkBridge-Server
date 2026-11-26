import os

to_delete = [

    ]

for file in os.listdir("opus_mt_models"):
    if "vi" in file:
        print("Deleting model:", file)
        os.system(f"rmdir /s /q opus_mt_models\\{file}")