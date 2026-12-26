CXXFLAGS = -O3 -std=c++17 -Wall -Wextra $(shell pkg-config --cflags libdrm)
dpi: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -ldrm -lturbojpeg
