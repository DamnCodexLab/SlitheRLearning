# 相機 → Pi 3 → RJ45 → Nexys A7-100T → VGA 螢幕

Pi 把相機的 JPEG 原樣送出，FPGA 解壓縮成 1920×1080，存進 DDR2，再以 1080p 60 Hz 從 VGA 輸出。

```text
相機 ─USB, JPEG→ Pi 去掉檔頭 ─RJ45, JPEG→ ethernet_rx → jpeg → vga ↔ DDR2
                                          收封包      解壓縮   └→ VGA 螢幕
```

Pi 與 FPGA 用一條專用網路線直連，螢幕接 FPGA 板上的 VGA 孔。以 Wi-Fi 或本機鍵盤操作 Pi，不要透過即將拔掉的網路線 SSH。
兩板各自供電，免接 GPIO、免設 IP。測試 bitstream 不驅動 JA，先關閉馬達電源。
若先前啟用了 DPI 相機服務，先停用它以釋放相機。

## 1. FPGA

在 fpga/ethernet 執行以下指令，約需 6 分鐘。build.tcl 依 mig.prj 產生 DDR2 控制器。

```sh
vivado -mode batch -source build.tcl
```

用 Vivado Hardware Manager 載入 build/ethernet_test.bit，斷電就消失。
要斷電後保留，把 build/ethernet_test.bin 寫進 flash（s25fl128sxxxxxx0-spi-x1_x2_x4），JP1 放在 QSPI。
flash 只放得下一份設計，會蓋掉 [dwc](../dwc/README.md) 的控制器。

板上 100 MHz 產生 50 MHz 給 RMII 與 PHY。等待自動協商完成。
DDR2 跑 325 MHz，它的控制器產生解碼用的 81.25 MHz。VGA 像素時脈 148.5 MHz。
XDC 依 LAN8720A CLKIN 模式估算輸入時序，板上走線額外延遲上限暫估 1 ns。
上板前檢查 build/timing.rpt 和實際板號。[Nexys 手冊 §4](https://www.secs.oakland.edu/~llamocca/Courses/ECE2700/Boards/NexysA7_rm.pdf#page=11) · [腳位](https://github.com/Digilent/digilent-xdc/blob/master/Nexys-A7-100T-Master.xdc)

載入後螢幕應該有訊號但全黑，代表 VGA 正常、還沒收到畫面。

## 2. Pi

複製 fpga/ethernet 和同層的 fpga/camera.hpp，進入 fpga/ethernet。
以下 eth0 請依 ip -br link 的有線介面名稱替換。需 100Mb/s、Full Duplex、Link detected yes。
若拔線或無法送出，先檢查網路管理服務是否讓介面維持 UP。

```sh
sudo apt update
sudo apt install build-essential libturbojpeg0-dev ethtool v4l-utils
make
ip -br link
sudo ip link set eth0 up
sudo ethtool eth0
sudo ./sender pattern eth0
```

* LED0 每顯示 8 張完整畫面翻轉，30 FPS 時約每 0.27 秒翻轉一次。
* LED1 亮表示 PHY 已離開 reset。連線速率看 ethtool。
* LED2 亮表示 DDR2 校正完成。沒亮就不會有畫面。
* LED3 亮表示曾丟掉畫面：封包錯誤、遺失，或 Pi 送到一半停止。重新載入設計才會熄滅。

螢幕應出現靜止的測試圖，填滿 16:9 畫面：紅色往右增加，綠色往下增加，藍色是 120 像素的棋盤格。
Ctrl+C 結束 pattern。選用支援 1920×1080 MJPG 的相機節點。

```sh
v4l2-ctl -d /dev/video0 --list-formats-ext
sudo ./sender camera eth0 /dev/video0
```

Pi 每 150 張報告速率和 JPEG 大小，收圖以 LED0 為準。
相機只要輸出 1920×1080、4:2:2、標準 Huffman 表的 MJPG，innomaker U20CAM 就是這樣。
其他格式 sender 會拒絕並顯示訊息。Huffman 表不檢查，用了別的表畫面會是亂的。
此版只顯示畫面，沒有 CV、回傳縮圖或馬達控制。

要留下相機看到的畫面，在最後加一個檔名。sender 把送出的每張 JPEG 原樣接在檔案後面，
Ctrl+C 結束後轉成影片，或把檔案複製出去：

```sh
sudo ./sender camera eth0 /dev/video0 ~/run.mjpeg
ffmpeg -framerate 30 -i ~/run.mjpeg -c copy ~/run.avi
```

檔案裡沒有時間，`-framerate` 填 sender 報的速率。Pi 3B+ 的卡量到每秒寫 16 MB，網路線最多送
12.5 MB，所以錄影不拖慢送圖。卡滿了只停止錄，圖照送。

停送或斷線時螢幕會停在最後一張完整的畫面，是否仍在更新要看 LED0。
VGA 每色只有 4 bits，漸層會有色階。

## 資料格式

Linux AF_PACKET SOCK_DGRAM 由核心填入 Ethernet header，網卡加 FCS。
目的 MAC 02:00:00:00:00:01，EtherType 0x88B5。只使用無 VLAN 的直連網路。
payload 為大端 uint16 frame ID、uint16 packet index，再接 1024 bytes。每張畫面從 packet 0 開始，依序是
亮度與彩度的量化表各 64 bytes（zigzag 順序）、JPEG 的壓縮資料（0xFF 後面補的 0 已去掉），最後補 0 到整包。

FCS 正確的封包才會交給解碼器。封包遺失或錯誤時捨棄該張剩下的部分，螢幕留在上一張，不會出現壞掉的畫面。
解碼器同時處理三件事：Huffman 解碼、IDCT、轉成 RGB，一張約 225 萬個時脈，28 ms，最快 36 FPS。
收到的資料先存在 128 KB 的 block RAM，所以 Pi 不必控制送出的速度。DDR2 放三張畫面，新的一張收完才換上。

沒有重傳。未來接馬達需獨立的逾時停機機制。

## RTL 模擬

```sh
iverilog -g2012 -s ethernet_tb -o /tmp/nettb ethernet_rx.sv ethernet_tb.sv && vvp /tmp/nettb
iverilog -g2012 -s jpeg_tb -o /tmp/jpegtb jpeg.sv jpeg_tb.sv && vvp /tmp/jpegtb
iverilog -g2012 -s vga_tb -o /tmp/vgatb vga.sv vga_tb.sv && vvp /tmp/vgatb
```

沒有 iverilog 時可用 Vivado 內建的模擬器，三個測試都一樣：

```sh
xvlog -sv jpeg.sv jpeg_tb.sv
xelab jpeg_tb -timescale 1ns/1ps -s sim
xsim sim -R
```
