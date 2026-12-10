CC      ?= gcc
CFLAGS  := -std=c11 -O3 -march=native -Wall -Wextra -Werror -fPIC
LDFLAGS := -shared -lm

TARGET_QIF    := libquant_iforest.so
TARGET_CACHES := libips_caches_c11.so
TARGET_L1     := liblevel1_temporal.so
TARGET_L2     := liblevel2_predictor.so
TARGET_L3     := liblevel3_cross_id.so
TEST_TSAN     := build_test_c11_tsan
TEST_ASAN     := build_test_c11_asan

.PHONY: all clean test_sanitizers

all: $(TARGET_QIF) $(TARGET_CACHES) $(TARGET_L1) $(TARGET_L2) $(TARGET_L3)

$(TARGET_QIF): csrc/quant_iforest.c csrc/quant_iforest.h
	$(CC) $(CFLAGS) csrc/quant_iforest.c -o $(TARGET_QIF) $(LDFLAGS)

$(TARGET_CACHES): csrc/ips_caches_c11.c csrc/ips_caches_c11.h
	$(CC) $(CFLAGS) csrc/ips_caches_c11.c -o $(TARGET_CACHES) $(LDFLAGS)

$(TARGET_L1): csrc/level1_temporal.c csrc/level1_temporal.h csrc/ips_caches_c11.c csrc/ips_caches_c11.h
	$(CC) $(CFLAGS) csrc/level1_temporal.c csrc/ips_caches_c11.c -o $(TARGET_L1) $(LDFLAGS)

$(TARGET_L2): csrc/level2_predictor.c csrc/level2_predictor.h csrc/ips_caches_c11.c csrc/ips_caches_c11.h
	$(CC) $(CFLAGS) csrc/level2_predictor.c csrc/ips_caches_c11.c -o $(TARGET_L2) $(LDFLAGS)

$(TARGET_L3): csrc/level3_cross_id.c csrc/level3_cross_id.h csrc/ips_caches_c11.h
	$(CC) $(CFLAGS) csrc/level3_cross_id.c -o $(TARGET_L3) $(LDFLAGS)

$(TEST_TSAN): csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/ips_caches_c11.h csrc/level3_cross_id.c csrc/level3_cross_id.h
	$(CC) -std=c11 -O2 -g -fsanitize=thread -Wall -Wextra -Werror -pthread \
		csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/level3_cross_id.c -lm -o $(TEST_TSAN)

$(TEST_ASAN): csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/ips_caches_c11.h csrc/level3_cross_id.c csrc/level3_cross_id.h
	$(CC) -std=c11 -O2 -g -fsanitize=address,undefined -Wall -Wextra -Werror -pthread \
		csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/level3_cross_id.c -lm -o $(TEST_ASAN)

test_sanitizers: $(TEST_TSAN) $(TEST_ASAN)
	./$(TEST_TSAN)
	./$(TEST_ASAN)

clean:
	rm -f $(TARGET_QIF) $(TARGET_CACHES) $(TARGET_L1) $(TARGET_L2) $(TARGET_L3) $(TEST_TSAN) $(TEST_ASAN)
