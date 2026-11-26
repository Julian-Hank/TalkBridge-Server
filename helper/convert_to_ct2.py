import subprocess
from pathlib import Path

SRC = Path("opus_mt_models")
DST = Path("ct2_models")

didnt_work = []

for model_dir in sorted(SRC.iterdir()):
    if not model_dir.is_dir():
        continue
    out = DST / model_dir.name
    if out.exists():
        print("Skipping existing model:", out)
        continue
    try:
        # subprocess.run([
        #     "ct2-transformers-converter",
        #     "--model", str(model_dir),
        #     "--output_dir", str(out),
        #     "--quantization", "int8_float16",
        #     "--copy_files", "source.spm", "target.spm", "tokenizer_config.json", "vocab.json",
        # ], check=True)
        wanted = ["source.spm", "target.spm", "tokenizer_config.json", "vocab.json"]
        files = [f for f in wanted if (model_dir / f).exists()]
        cmd = ["ct2-transformers-converter", "--model", str(model_dir),
            "--output_dir", str(out), "--quantization", "int8_float16"]
        if files:
            cmd += ["--copy_files", *files]
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print("Error converting model:", model_dir, e)
        didnt_work.append(str(model_dir))
        

print("\n")
print("Models that didn't work:")
print("-"*20)
for model in didnt_work:
    print(model)