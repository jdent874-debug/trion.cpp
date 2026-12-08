define newline


endef

$(error Build system changed:$(newline)\
The Makefile build has been replaced by CMake.$(newline)$(newline)\
For build instructions see the Build section of README.md:$(newline)\
cmake -B build && cmake --build build --config Release -j$(newline)${newline})
