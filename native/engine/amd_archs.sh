# The AMD chips every native engine is compiled for, shared by the build.sh files. Named one by one: LLVM's generic
# targets (gfx11-generic, ...) crash the ROCm 7.2.1 runtime Skryb installs, though the driver's own runtime takes them.
RX_5000=gfx1010,gfx1012
RX_6000=gfx1030,gfx1031,gfx1032,gfx1034,gfx1035
RX_7000=gfx1100,gfx1101,gfx1102,gfx1103,gfx1150,gfx1151,gfx1152,gfx1153
RX_9000=gfx1200,gfx1201
AMD_ARCHS=${AMD_ARCHS:-$RX_5000,$RX_6000,$RX_7000,$RX_9000}  # AMD_ARCHS=gfx1200 before a build makes it for one card, in seconds
