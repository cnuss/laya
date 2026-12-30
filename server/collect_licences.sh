#!/bin/sh
# The notices that the licences of the crates in the executable require.
#
#     ./collect_licences.sh OUTPUT_FOLDER
set -eu
mkdir -p "$1"
output_folder=$(cd "$1" && pwd)
cd "$(dirname "$0")"
cargo tree --locked --edges normal --prefix none --no-dedupe --format '{p}	{l}	{r}' | grep -v "($PWD)" | sort -u > "$output_folder/crates.tsv"
registry_folder=$(echo "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/)
cut -f1 "$output_folder/crates.tsv" | sed 's/ (proc-macro)//; s/ v/-/' | sort -u | while read -r crate; do
  find "$registry_folder/$crate" -maxdepth 1 -type f \( -iname 'license*' -o -iname 'copying*' -o -iname 'notice*' \) \
    -exec sh -c 'mkdir -p "$1" && cp "$2" "$1/"' _ "$output_folder/$crate" {} \;
done
