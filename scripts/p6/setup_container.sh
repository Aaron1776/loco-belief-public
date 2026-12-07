#!/usr/bin/env bash
# Phase 6 (6.1): set up the module container loco-p6onto on the DGX Spark host.
#
# Run on the Spark host from the root of the P6 worktree
# (~/Documents/NeuroSymbolic_NLP/Project/loco-belief-wt-p6-onto). Approved
# 2026-11-16. Values are pinned in src/ontology/sources.py; tests/test_p6_setup.py checks that this
# script repeats them exactly.
#
# Environment:
#   PRINT_ONLY=1   print every command instead of running it (no side effects)
#   MAIN_CLONE     main clone holding data/raw/ontologies (default ../loco-belief)
#   MEMORY         container memory cap (default 32g; 48g approved as the fallback for Mondo)
#   HEAP           Java heap for ROBOT (default 24G; 40G with MEMORY=48g)
#   STEPS          space-separated subset of: ontologies container jdk robot network versions
#                  (default: all, in that order)
#
# Steps:
#   ontologies  copy doid.owl, doid-merged.owl (1.5 addendum) and mondo.owl from the main clone (plain cp on the same machine),
#               make the copies read-only, check size and sha256 against verification 1.5
#   container   docker run, no --gpus (no GPU), CUDA hidden, capped memory and CPUs, only this
#               worktree mounted (D4)
#   jdk         apt install of the Java runtime inside this container only (root)
#   robot       download robot.jar to a temporary name, check sha256, then move into place
#   network     disconnect the container from the bridge network (no network for jobs)
#   versions    print java and ROBOT versions, the jar's sha256 and the apt package version
set -euo pipefail

CONTAINER=loco-p6onto
IMAGE=loco-belief:dev
JDK_APT_PACKAGE=openjdk-17-jre-headless
ROBOT_URL=https://github.com/ontodev/robot/releases/download/v1.9.11/robot.jar
ROBOT_SHA256=53cd275c8e4c0dad1fc2c1c34174876795cd7d6b6926e1444adcbb0cb3c7ab26
ROBOT_JAR=/opt/robot/robot.jar
DOID_SHA256=7b80ccc70f5d84e7bf3dd93fd2a2f3883506076e35f592bd750490708bb5ab1f
DOID_SIZE=28804846
MONDO_SHA256=cbf3e02cc0aefed4fa6925162a5b1d1a48fbf0418586341967d5fd68fd7185d1
MONDO_SIZE=254759953
DOID_MERGED_SHA256=292972e4e1b9610d4b7243327176d442a27cc802a640e8da2540eba969b0310a
DOID_MERGED_SIZE=31149648

PRINT_ONLY=${PRINT_ONLY:-0}
MAIN_CLONE=${MAIN_CLONE:-../loco-belief}
MEMORY=${MEMORY:-32g}
HEAP=${HEAP:-24G}
STEPS=${STEPS:-"ontologies container jdk robot network versions"}
WT=$(pwd)

run() {
  # Print the command, then run it unless PRINT_ONLY=1.
  echo "+ $*"
  if [[ "$PRINT_ONLY" != "1" ]]; then
    bash -c "$*"
  fi
}

step_ontologies() {
  run "mkdir -p data/raw/ontologies"
  for f in doid doid-merged mondo; do
    if [[ "$PRINT_ONLY" == "1" || ! -e "data/raw/ontologies/$f.owl" ]]; then
      run "cp --preserve=timestamps '$MAIN_CLONE/data/raw/ontologies/$f.owl' data/raw/ontologies/$f.owl"
    fi
  done
  run "chmod a-w data/raw/ontologies/doid.owl data/raw/ontologies/doid-merged.owl data/raw/ontologies/mondo.owl"
  run "stat -c '%n %s' data/raw/ontologies/doid.owl data/raw/ontologies/doid-merged.owl data/raw/ontologies/mondo.owl"
  run "printf '%s  %s\n' $DOID_SHA256 data/raw/ontologies/doid.owl $DOID_MERGED_SHA256 data/raw/ontologies/doid-merged.owl $MONDO_SHA256 data/raw/ontologies/mondo.owl | sha256sum -c -"
  run "test \$(stat -c %s data/raw/ontologies/doid.owl) -eq $DOID_SIZE && test \$(stat -c %s data/raw/ontologies/doid-merged.owl) -eq $DOID_MERGED_SIZE && test \$(stat -c %s data/raw/ontologies/mondo.owl) -eq $MONDO_SIZE"
}

step_container() {
  run "docker run -dit --name $CONTAINER --memory $MEMORY --cpus 8 --shm-size 1g -e CUDA_VISIBLE_DEVICES= -e ROBOT_JAVA_ARGS=-Xmx$HEAP -v '$WT':/workspace -w /workspace $IMAGE"
}

step_jdk() {
  run "docker exec -u 0 $CONTAINER bash -c 'apt-get update && apt-cache policy $JDK_APT_PACKAGE && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends $JDK_APT_PACKAGE'"
}

step_robot() {
  run "docker exec -u 0 $CONTAINER bash -c 'mkdir -p /opt/robot && curl -fLsS --retry 3 -o $ROBOT_JAR.download $ROBOT_URL && echo \"$ROBOT_SHA256  $ROBOT_JAR.download\" | sha256sum -c - && mv $ROBOT_JAR.download $ROBOT_JAR && chmod 644 $ROBOT_JAR'"
}

step_network() {
  run "docker network disconnect bridge $CONTAINER"
}

step_versions() {
  run "docker exec -u 1000:1000 $CONTAINER bash -c 'java -version 2>&1; java \$ROBOT_JAVA_ARGS -jar $ROBOT_JAR --version; sha256sum $ROBOT_JAR; dpkg -s $JDK_APT_PACKAGE | grep -E \"^(Package|Version|Architecture):\"; echo ROBOT_JAVA_ARGS=\$ROBOT_JAVA_ARGS'"
  run "docker inspect -f 'memory={{.HostConfig.Memory}} nanocpus={{.HostConfig.NanoCpus}} networks={{json .NetworkSettings.Networks}} devices={{json .HostConfig.DeviceRequests}}' $CONTAINER"
}

for s in $STEPS; do
  echo "== step $s"
  "step_$s"
done
