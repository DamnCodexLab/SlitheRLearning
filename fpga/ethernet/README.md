# 相機 → Pi 3 → RJ45 → Nexys A7-100T → VGA 螢幕

Pi 把相機畫面縮成 640×360 送出，FPGA 存進 block RAM，再以 1280×720 60 Hz 從 VGA 輸出。
Pi 與 FPGA 用一條專用網路線直連，螢幕接 FPGA 板上的 VGA 孔。以 Wi-Fi 或本機鍵盤操作 Pi，不要透過即將拔掉的網路線 SSH。
兩板各自供電，免接 GPIO、免設 IP。測試 bitstream 不驅動 JA，先關閉馬達電源。
若先前啟用了 DPI 相機服務，先停用它以釋放相機。

## 1. FPGA

在 fpga/ethernet 執行以下指令。用 Vivado Hardware Manager 載入 build/ethernet_test.bit。

```sh
vivado -mode batch -source build.tcl
```

板上 100 MHz 產生 50 MHz 給 RMII 與 PHY。等待自動協商完成。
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

* LED0 每收到 8 張完整畫面翻轉，15 FPS 時約每 0.53 秒翻轉一次。
* LED1 亮表示 PHY 已離開 reset。連線速率看 ethtool。
* LED2 亮表示最近完成的畫面符合測試圖。停送時燈號會保留，務必同時看 LED0。
* LED3 亮表示曾偵測封包錯誤或順序中斷，重新燒錄清除。整張都沒收到時無法偵測。

螢幕應出現靜止的彩色漸層格子，填滿 16:9 畫面。
Ctrl+C 結束 pattern。選用支援 1920×1080 MJPG 的相機節點。

```sh
v4l2-ctl -d /dev/video0 --list-formats-ext
sudo ./sender camera eth0 /dev/video0
```

相機模式 LED2 通常熄滅。Pi 每 75 張報告排程速率，收圖以 LED0 為準。
相機與網路共用 Pi 3 的 USB 資源，實機可能低於 15 FPS。每 3×3 取中心點，
小色標可能消失，需先用錄影確認追蹤精度。此版只顯示畫面，沒有 CV、回傳縮圖或馬達控制。

停送或斷線時螢幕會停在最後的畫面，是否仍在更新要看 LED0。
VGA 每色只有 4 bits，漸層會有色階。記憶體只放得下一張畫面，所以新畫面由上往下覆蓋舊畫面，
移動的物體可能出現橫向斷層，錯誤封包的像素也會短暫顯示。

## 資料格式

Linux AF_PACKET SOCK_DGRAM 由核心填入 Ethernet header，網卡加 FCS。
目的 MAC 02:00:00:00:00:01，EtherType 0x88B5。只使用無 VLAN 的直連網路。
payload 為大端 uint16 frame ID、uint16 packet index (0–719)、320 組 RGB888。
每行兩包，偶數包從 x=0 開始，奇數包從 x=320 開始。測試圖為 x、y、x XOR y 的低八位。
每包含前導、FCS、IFG 共 1002 bytes，720 包約 57.72 ms，15 FPS 占 86.57 Mb/s。

ethernet_rx 在 valid 時輸出 x、y、rgb。frame_start 清空本幀累計，
只有 frame_ok 才能提交結果。FCS 在像素後抵達，error 或新 frame_start 時捨棄未完成結果。
沒有重傳。未來接馬達需獨立的逾時停機機制。

## RTL 模擬

```sh
iverilog -g2012 -s ethernet_tb -o /tmp/nettb ethernet_rx.sv ethernet_tb.sv
vvp /tmp/nettb
iverilog -g2012 -s vga_tb -o /tmp/vgatb vga.sv vga_tb.sv
vvp /tmp/vgatb
```

沒有 iverilog 時可用 Vivado 內建的模擬器。

```sh
xvlog -sv vga.sv vga_tb.sv
xelab vga_tb -s sim
xsim sim -R
```
