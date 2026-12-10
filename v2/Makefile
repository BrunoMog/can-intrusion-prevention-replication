CC      ?= gcc
CFLAGS  := -std=c11 -O3 -march=native -Wall -Wextra -Werror -fPIC
LDFLAGS := -shared -lm

TARGET  := libquant_iforest.so
SRCS    := csrc/quant_iforest.c
HDRS    := csrc/quant_iforest.h

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET)
