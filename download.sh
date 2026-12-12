#!/bin/bash
# Downloads HunyuanVideo 1.5 480p weights for this MLX port. Network only, no GPU work.
#
#   ./download.sh <dest-dir> [variant ...]        (or set HY15_MODELS and omit <dest-dir>)
#
# Variants: 480p_t2v 480p_t2v_distilled 480p_i2v 480p_i2v_distilled 480p_i2v_step_distilled
# Default: 480p_t2v_distilled 480p_i2v_step_distilled. Shared parts (text encoders, tokenizers, VAE,
# SigLIP) are ~19 GB; each transformer is ~31 GB (16 GB for 480p_i2v_step_distilled).
#
# Source: the diffusers-format conversions of Tencent's weights published on Hugging Face by
# hunyuanvideo-community, pinned by commit. They carry every component with diffusers key names, which is
# the layout this port loads. Needs the `hf` CLI (pip install huggingface_hub). Resumable.
set -euo pipefail

cat <<'NOTICE'
==========================================================================================
MODEL LICENCE
This script downloads Tencent's HunyuanVideo 1.5 model weights. They are not part of this
repository, which does not include or redistribute them and grants no rights to the model.

The weights are licensed by Tencent under the Tencent Hunyuan Community License Agreement:
  https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE
You must read and accept that licence yourself before downloading or using them.
That licence does not apply in the European Union, the United Kingdom or South Korea.
==========================================================================================
NOTICE

if [ "${HY15_ACCEPT_LICENSE:-}" != "1" ]; then
  read -r -p "Type 'yes' if you have read and accepted the Tencent Hunyuan Community License: " ans
  [ "$ans" = "yes" ] || { echo "Not downloading."; exit 1; }
fi

M="${1:-${HY15_MODELS:-}}"
[ -n "$M" ] || { echo "usage: $0 <dest-dir> [variant ...]   (or set HY15_MODELS)"; exit 2; }
[ $# -gt 0 ] && shift
VARIANTS=("$@")
[ ${#VARIANTS[@]} -gt 0 ] || VARIANTS=(480p_t2v_distilled 480p_i2v_step_distilled)
command -v hf >/dev/null || { echo "the 'hf' CLI is missing: pip install huggingface_hub"; exit 2; }
mkdir -p "$M"
export HF_HUB_DISABLE_TELEMETRY=1
ORG=hunyuanvideo-community/HunyuanVideo-1.5-Diffusers

rev_of() {
  case "$1" in
    480p_t2v) echo 286be7ce72277246578a3e3cc2487e95ddae5bcf ;;
    480p_i2v) echo 5a700ee883ff4c1b3d887ec4188755a7a5e2f698 ;;
    480p_i2v_step_distilled) echo 854c04a4c8a53d990b418c7478f0802c0fc8c726 ;;
    480p_t2v_distilled) echo 1abb14f06518f37448dcf3a6917dd086dd7045c7 ;;
    480p_i2v_distilled) echo 6646f2a9838d6d0e8b0ff631070ec35b482c0056 ;;
    *) echo "unknown variant: $1" >&2; exit 2 ;;
  esac
}

dl() { # variant revision dest [include patterns...]
  local v="$1" rev="$2" dest="$3"; shift 3
  local inc=(); for p in "$@"; do inc+=(--include "$p"); done
  echo "$(date '+%F %T') START $ORG-$v@$rev -> $dest"
  hf download "$ORG-$v" --revision "$rev" "${inc[@]}" --local-dir "$M/$dest"
  echo "$(date '+%F %T') DONE  $v -> $dest"
}

for v in "${VARIANTS[@]}"; do rev_of "$v" >/dev/null; done
# Shared parts (identical files in every 480p repo): text encoders, tokenizers, VAE, configs
dl 480p_t2v "$(rev_of 480p_t2v)" shared \
  "text_encoder/*" "text_encoder_2/*" "tokenizer/*" "tokenizer_2/*" "vae/*" "model_index.json" "README.md"
# SigLIP image encoder (image-to-video only)
dl 480p_i2v "$(rev_of 480p_i2v)" shared "image_encoder/*" "feature_extractor/*"
for v in "${VARIANTS[@]}"; do
  dl "$v" "$(rev_of "$v")" "$v" "transformer/*" "scheduler/*" "guider/*" "model_index.json"
done
echo "$(date '+%F %T') finished: $M"
