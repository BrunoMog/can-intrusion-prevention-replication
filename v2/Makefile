CC            ?= gcc
PROFILE       ?= native
CROSS_COMPILE ?=

ifneq ($(CROSS_COMPILE),)
CC := $(CROSS_COMPILE)gcc
endif

CFLAGS_BASE          := -std=c11 -O3 -Wall -Wextra -Werror -fPIC
CFLAGS_ARCH_native   := -march=native
CFLAGS_ARCH_portable :=
CFLAGS_ARCH_rpi4     := -mcpu=cortex-a72

ifeq ($(origin CFLAGS_ARCH_$(PROFILE)), undefined)
$(error Unsupported PROFILE='$(PROFILE)'. Expected: native, portable, rpi4)
endif

CFLAGS      := $(CFLAGS_BASE) $(CFLAGS_ARCH_$(PROFILE))
LDFLAGS     := -shared -lm
BUILD_DIR   := build/$(PROFILE)
SAN_DIR     := $(BUILD_DIR)/sanitizers
FLAGS_STAMP := $(BUILD_DIR)/.flags

SAN_COMMON_FLAGS := -std=c11 -O2 -g -Wall -Wextra -Werror -pthread $(CFLAGS_ARCH_$(PROFILE))

FLAGS_SIG := $(CC)|$(CPPFLAGS)|$(CFLAGS)|$(LDFLAGS)|$(LDLIBS)
ifneq ($(MAKECMDGOALS),clean)
_SYNC_FLAGS := $(shell mkdir -p $(BUILD_DIR); prev=$$(cat $(FLAGS_STAMP) 2>/dev/null || true); if [ "$$prev" != "$(FLAGS_SIG)" ]; then printf '%s' '$(FLAGS_SIG)' > $(FLAGS_STAMP); fi)
endif

TARGET_QIF    := libquant_iforest.so
TARGET_CACHES := libips_caches_c11.so
TARGET_L1     := liblevel1_temporal.so
TARGET_L2     := liblevel2_predictor.so
TARGET_L3     := liblevel3_cross_id.so

BUILD_SO_TARGETS := \
	$(BUILD_DIR)/$(TARGET_QIF) \
	$(BUILD_DIR)/$(TARGET_CACHES) \
	$(BUILD_DIR)/$(TARGET_L1) \
	$(BUILD_DIR)/$(TARGET_L2) \
	$(BUILD_DIR)/$(TARGET_L3)

ALL_CSRC := \
	csrc/quant_iforest.c \
	csrc/ips_caches_c11.c \
	csrc/level1_temporal.c \
	csrc/level2_predictor.c \
	csrc/level3_cross_id.c

ALL_HDRS := \
	csrc/quant_iforest.h \
	csrc/ips_caches_c11.h \
	csrc/level1_temporal.h \
	csrc/level2_predictor.h \
	csrc/level3_cross_id.h

.PHONY: all clean test_sanitizers bench_kernels test_c11_plain test_c11_tsan test_c11_asan bench_kernels_asan

ifeq ($(PROFILE),native)
all: $(TARGET_QIF) $(TARGET_CACHES) $(TARGET_L1) $(TARGET_L2) $(TARGET_L3)

$(TARGET_QIF): $(BUILD_DIR)/$(TARGET_QIF)
	cp -f $< $@

$(TARGET_CACHES): $(BUILD_DIR)/$(TARGET_CACHES)
	cp -f $< $@

$(TARGET_L1): $(BUILD_DIR)/$(TARGET_L1)
	cp -f $< $@

$(TARGET_L2): $(BUILD_DIR)/$(TARGET_L2)
	cp -f $< $@

$(TARGET_L3): $(BUILD_DIR)/$(TARGET_L3)
	cp -f $< $@
else
.PHONY: $(TARGET_QIF) $(TARGET_CACHES) $(TARGET_L1) $(TARGET_L2) $(TARGET_L3)
all: $(BUILD_SO_TARGETS)

$(TARGET_QIF): $(BUILD_DIR)/$(TARGET_QIF)
$(TARGET_CACHES): $(BUILD_DIR)/$(TARGET_CACHES)
$(TARGET_L1): $(BUILD_DIR)/$(TARGET_L1)
$(TARGET_L2): $(BUILD_DIR)/$(TARGET_L2)
$(TARGET_L3): $(BUILD_DIR)/$(TARGET_L3)
endif

$(FLAGS_STAMP):
	@mkdir -p $(BUILD_DIR)
	@printf '%s' '$(FLAGS_SIG)' > $@

$(BUILD_DIR)/$(TARGET_QIF): csrc/quant_iforest.c csrc/quant_iforest.h $(FLAGS_STAMP)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) csrc/quant_iforest.c -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD_DIR)/$(TARGET_CACHES): csrc/ips_caches_c11.c csrc/ips_caches_c11.h $(FLAGS_STAMP)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) csrc/ips_caches_c11.c -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD_DIR)/$(TARGET_L1): csrc/level1_temporal.c csrc/level1_temporal.h csrc/ips_caches_c11.c csrc/ips_caches_c11.h $(FLAGS_STAMP)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) csrc/level1_temporal.c csrc/ips_caches_c11.c -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD_DIR)/$(TARGET_L2): csrc/level2_predictor.c csrc/level2_predictor.h csrc/ips_caches_c11.c csrc/ips_caches_c11.h $(FLAGS_STAMP)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) csrc/level2_predictor.c csrc/ips_caches_c11.c -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD_DIR)/$(TARGET_L3): csrc/level3_cross_id.c csrc/level3_cross_id.h csrc/ips_caches_c11.h $(FLAGS_STAMP)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) csrc/level3_cross_id.c -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD_DIR)/build_bench_kernels: csrc/bench_kernels.c $(ALL_CSRC) $(ALL_HDRS) $(FLAGS_STAMP)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DIPS_BUILD_PROFILE='"$(PROFILE)"' -DIPS_BUILD_CFLAGS='"$(CFLAGS)"' \
		csrc/bench_kernels.c $(ALL_CSRC) -lm -pthread -o $@ $(LDLIBS)

bench_kernels: $(BUILD_DIR)/build_bench_kernels

$(BUILD_DIR)/build_test_c11_plain: csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/ips_caches_c11.h csrc/level3_cross_id.c csrc/level3_cross_id.h $(FLAGS_STAMP)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/level3_cross_id.c \
		-lm -pthread -o $@ $(LDLIBS)

test_c11_plain: $(BUILD_DIR)/build_test_c11_plain

$(SAN_DIR)/build_test_c11_tsan: csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/ips_caches_c11.h csrc/level3_cross_id.c csrc/level3_cross_id.h $(FLAGS_STAMP)
	@mkdir -p $(SAN_DIR)
	$(CC) $(CPPFLAGS) $(SAN_COMMON_FLAGS) -fsanitize=thread \
		csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/level3_cross_id.c -lm -o $@ $(LDLIBS)

$(SAN_DIR)/build_test_c11_asan: csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/ips_caches_c11.h csrc/level3_cross_id.c csrc/level3_cross_id.h $(FLAGS_STAMP)
	@mkdir -p $(SAN_DIR)
	$(CC) $(CPPFLAGS) $(SAN_COMMON_FLAGS) -fsanitize=address,undefined \
		csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/level3_cross_id.c -lm -o $@ $(LDLIBS)

test_c11_tsan: $(SAN_DIR)/build_test_c11_tsan
test_c11_asan: $(SAN_DIR)/build_test_c11_asan

test_sanitizers: $(SAN_DIR)/build_test_c11_tsan $(SAN_DIR)/build_test_c11_asan
	./$(SAN_DIR)/build_test_c11_tsan
	./$(SAN_DIR)/build_test_c11_asan

$(SAN_DIR)/build_bench_kernels_asan: csrc/bench_kernels.c $(ALL_CSRC) $(ALL_HDRS) $(FLAGS_STAMP)
	@mkdir -p $(SAN_DIR)
	$(CC) $(CPPFLAGS) $(SAN_COMMON_FLAGS) -fsanitize=address,undefined \
		-DIPS_BUILD_PROFILE='"$(PROFILE)"' -DIPS_BUILD_CFLAGS='"$(CFLAGS)"' \
		csrc/bench_kernels.c $(ALL_CSRC) -lm -o $@ $(LDLIBS)

bench_kernels_asan: $(SAN_DIR)/build_bench_kernels_asan
	./$(SAN_DIR)/build_bench_kernels_asan \
		--samples 2000 --warmup 200 --batch-size 64 --batches 50 --integrity-iters 20000 \
		--output $(SAN_DIR)/bench_asan_smoke.json

clean:
	rm -rf build $(TARGET_QIF) $(TARGET_CACHES) $(TARGET_L1) $(TARGET_L2) $(TARGET_L3) build_test_c11_tsan build_test_c11_asan
