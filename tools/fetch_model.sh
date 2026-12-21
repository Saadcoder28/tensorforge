#!/usr/bin/env bash
# Downloads SmolLM2-135M-Instruct (Apache-2.0, about 270 MB) into models/ and verifies it.
set -euo pipefail

name=SmolLM2-135M-Instruct
revision=12fd25f77366fa6b3b4b768ec3050bf629380bac
root=$(cd "$(dirname "$0")/.." && pwd)
target=${1:-$root/models/$name}

mkdir -p "$target"
cd "$target"
for file in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  [ -f "$file" ] && continue
  echo "downloading $file"
  # The temporary name keeps an interrupted download from looking complete.
  curl --fail --location --silent --show-error --output "$file.part" \
    "https://huggingface.co/HuggingFaceTB/$name/resolve/$revision/$file"
  mv "$file.part" "$file"
done

# macOS ships shasum, most Linux distributions ship sha256sum.
if command -v sha256sum >/dev/null; then verify=(sha256sum); else verify=(shasum -a 256); fi
"${verify[@]}" --check <<'SUMS'
8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a  config.json
9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c  tokenizer.json
4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df  tokenizer_config.json
5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c  model.safetensors
SUMS
echo "model ready in $target"
