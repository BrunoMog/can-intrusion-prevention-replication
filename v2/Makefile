CC      ?= gcc
CFLAGS  := -std=c11 -O3 -march=native -Wall -Wextra -Werror -fPIC
LDFLAGS := -shared -lm

TARGET_QIF    := libquant_iforest.so
TARGET_CACHES := libips_caches_c11.so
TEST_TSAN     := build_test_c11_tsan
TEST_ASAN     := build_test_c11_asan

.PHONY: all clean test_sanitizers

all: $(TARGET_QIF) $(TARGET_CACHES)

$(TARGET_QIF): csrc/quant_iforest.c csrc/quant_iforest.h
	$(CC) $(CFLAGS) csrc/quant_iforest.c -o $(TARGET_QIF) $(LDFLAGS)

$(TARGET_CACHES): csrc/ips_caches_c11.c csrc/ips_caches_c11.h
	$(CC) $(CFLAGS) csrc/ips_caches_c11.c -o $(TARGET_CACHES) $(LDFLAGS)

$(TEST_TSAN): csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/ips_caches_c11.h
	$(CC) -std=c11 -O2 -g -fsanitize=thread -Wall -Wextra -Werror -pthread \
		csrc/test_c11_tsan.c csrc/ips_caches_c11.c -o $(TEST_TSAN)

$(TEST_ASAN): csrc/test_c11_tsan.c csrc/ips_caches_c11.c csrc/ips_caches_c11.h
	$(CC) -std=c11 -O2 -g -fsanitize=address,undefined -Wall -Wextra -Werror -pthread \
		csrc/test_c11_tsan.c csrc/ips_caches_c11.c -o $(TEST_ASAN)

test_sanitizers: $(TEST_TSAN) $(TEST_ASAN)
	./$(TEST_TSAN)
	./$(TEST_ASAN)

clean:
	rm -f $(TARGET_QIF) $(TARGET_CACHES) $(TEST_TSAN) $(TEST_ASAN)
