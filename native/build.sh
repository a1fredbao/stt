#!/bin/sh
set -eu

native_directory=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project_directory=$(dirname -- "$native_directory")
module_cache="$project_directory/.build/module-cache"
mkdir -p "$module_cache"

exec /usr/bin/xcrun swiftc -O -whole-module-optimization \
    -module-cache-path "$module_cache" \
    -framework CoreML -framework Accelerate \
    "$native_directory/SenseVoice.swift" \
    -o "$project_directory/.build/sensevoice-coreml"
