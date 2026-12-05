#!/usr/bin/env bash
# Build the native RGB reader once at a stable location.
set -euo pipefail
: "${ENDFIGHT_RUNTIME:?Set ENDFIGHT_RUNTIME to the staged Fabric project}"
if [[ -z ${JAVA_HOME:-} ]]; then
    JAVA_HOME=$(java -XshowSettings:properties -version 2>&1 | awk '/java.home = /{print substr($0,index($0,"= ")+2)}')
    export JAVA_HOME
fi
case "$(uname -s)" in
    Linux) library=libnative-lib.so ;;
    Darwin) library=libnative-lib.dylib ;;
    *) echo "Unsupported game runtime platform" >&2; exit 1 ;;
esac
native_build="$ENDFIGHT_RUNTIME/endfight-native-build"
cmake -S "$ENDFIGHT_RUNTIME/src/main/cpp" -B "$native_build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_DISABLE_FIND_PACKAGE_PNG=ON
cmake --build "$native_build" --parallel "${SLURM_CPUS_PER_TASK:-4}"
cp "$native_build/$library" "$ENDFIGHT_RUNTIME/$library"
(cd "$ENDFIGHT_RUNTIME" && ./gradlew --no-daemon classes downloadAssets)
