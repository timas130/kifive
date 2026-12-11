# Plain-make alternative to CMakeLists.txt for the KiFive core tests (g++ or clang++, no Unreal).
#   make test                    # build with ASan/UBSan and run
#   make test STD=c++20 SAN=     # C++20, no sanitizers
#   make test CXX=clang++
CXX      ?= g++
STD      ?= c++17
SAN      ?= -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
OPT      ?= -O1 -g
BUILD    ?= build
CORE     := ../Source/KiFiveLiveLink/Private/Core
VECTORS  := $(abspath ../../../protocol/testvectors)
FIXTURES := $(abspath fixtures)

WARN      := -Wall -Wextra -Wpedantic -Wshadow -Wundef -Wcast-qual -Werror -fno-exceptions -fno-rtti
CORE_WARN := $(WARN) -Wconversion -Wsign-conversion -Wold-style-cast -Wnon-virtual-dtor -Woverloaded-virtual

CORE_SRCS := $(wildcard $(CORE)/*.cpp)
TEST_SRCS := $(wildcard test_*.cpp)
CORE_OBJS := $(patsubst $(CORE)/%.cpp,$(BUILD)/core/%.o,$(CORE_SRCS))
TEST_OBJS := $(patsubst %.cpp,$(BUILD)/tests/%.o,$(TEST_SRCS))
BIN       := $(BUILD)/kifive_core_tests

.PHONY: all test clean
all: $(BIN)

$(BUILD)/core/%.o: $(CORE)/%.cpp $(wildcard $(CORE)/*.h)
	@mkdir -p $(dir $@)
	$(CXX) -std=$(STD) $(OPT) $(SAN) $(CORE_WARN) -I$(CORE) -c $< -o $@

$(BUILD)/tests/%.o: %.cpp $(wildcard *.h) $(wildcard $(CORE)/*.h)
	@mkdir -p $(dir $@)
	$(CXX) -std=$(STD) $(OPT) $(SAN) $(WARN) -I$(CORE) -I. \
		-DKIFIVE_TESTVECTORS_DIR='"$(VECTORS)"' -DKIFIVE_FIXTURES_DIR='"$(FIXTURES)"' -c $< -o $@

$(BIN): $(CORE_OBJS) $(TEST_OBJS)
	$(CXX) $(SAN) $^ -o $@

test: $(BIN)
	$(BIN) --vectors $(VECTORS)

clean:
	rm -rf $(BUILD)
