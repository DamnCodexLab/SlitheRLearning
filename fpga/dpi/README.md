# Pi 3 Ubuntu → Nexys A7-100T

第一版只驗證 RGB888 影像傳輸。JA 沒有 PWM 輸出，測試時請關閉馬達電源。
設計值為 1920×1080 progressive，2200×1125 total，37.125 MHz，15 Hz。
Pi 即使沒有新影像也會重掃舊畫面。同步訊號正常不代表相機仍在更新。

## 接線

兩端斷電後依 [board.xdc](board.xdc) 每行右側的 GPIO、Pi **實體 pin** 和 Pmod 編號接線。
Pi GPIO0（實體 27）接 JB10 H16。JB、JC、JD、JXADC 的 5、11 是 GND，
依序接 Pi 6、9、14、20、25、30、34、39。兩板各自供電，不接電源腳。
用短線，PCLK 靠近地線。全部 GPIO 都給 DPI 使用，移除其他 HAT。
[Pi DPI](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#display-parallel-interface-dpi) ·
[Digilent XDC](https://github.com/Digilent/digilent-xdc/blob/master/Nexys-A7-100T-Master.xdc)

## Pi 端一次性設定

在 Pi 使用 SSH，以下從 fpga/dpi/pi 執行。預期 Ubuntu Server 和 Raspberry Pi firmware，
需要完整 KMS。先確認映像有提供兩個 overlay，再修改開機設定。

```sh
ls /boot/firmware/overlays/{vc4-kms-v3d,vc4-kms-dpi-generic}.dtbo
sudo apt update
sudo apt install build-essential pkg-config libdrm-dev libturbojpeg0-dev v4l-utils libdrm-tests
make -B
sudo cp -n /boot/firmware/config.txt /boot/firmware/config.txt.before-dpi
sudo install -m 644 dpi.txt /boot/firmware/dpi.txt
sudoedit /boot/firmware/config.txt
```

在 config.txt 的有效 [all] 區段確認只有一行 `dtoverlay=vc4-kms-v3d`。
若有 vc4-fkms-v3d，改用完整 KMS。停用其他占用 GPIO 的 overlay。
在檔尾加入以下設定，已啟用的 KMS 行不必重複。

```ini
[all]
dtoverlay=vc4-kms-v3d
include dpi.txt
```

重新開機。若無法開機，可在另一台電腦讀取開機分割區，將 config.txt.before-dpi 還原成 config.txt。
[官方 overlay 參數](https://github.com/raspberrypi/firmware/blob/master/boot/overlays/README)

```sh
sudo reboot
```

重新 SSH 登入後回到 fpga/dpi/pi。若是 Desktop，先儲存工作並登出桌面，
再由 SSH 執行 `sudo systemctl stop display-manager` 釋出 DRM master。測完用 start 恢復。
測試時拔掉 HDMI，避免與 DPI 共用顯示管線。

```sh
sudo modetest -M vc4 -c
sudo ./dpi pattern
```

應列出 DPI 1920×1080、37125 kHz、total 2200×1125。若看不到 DPI，
檢查 `sudo dmesg | grep -Ei 'vc4|dpi|drm'` 和 overlay。程式會拒絕其他時序。

## FPGA

從 fpga/dpi 在 Vivado shell 執行 `vivado -mode batch -source build.tcl`。
保持 Pi pattern 運行，再由 Hardware Manager 載入 build/dpi_test.bit。
Pi 送 R=x、G=y、B=x XOR y 的低八位。FPGA 在 PCLK 下降緣取樣，預期 DE、VSYNC 高有效。
XDC 的 ±3 ns 是初始假設。上板須量測實際 PCLK、取樣邊緣和各線偏移，再更新約束。

| LED | 判讀 |
|---|---|
| 0 | 每 8 張翻轉，15 Hz 時約 0.53 秒翻轉一次。停止閃爍時勿相信其他燈的舊值 |
| 1 | 上一幀行長、行數、有效寬高及總週期正確 |
| 2 | 上一幀時序及每個測試像素正確 |
| 3 | 曾經出錯，重新載入 bitstream 清除 |

建議 pattern 連跑至少 67 秒，LED0 持續閃、1 和 2 亮、3 滅。
若僅 LED2 不亮，檢查 RGB 順序、各 bit 接線、時脈相位。
只跑模擬可用以下指令。

```sh
iverilog -g2012 -s dpi_rx_tb -o /tmp/dpi_tb dpi_rx.sv dpi_test.sv dpi_rx_tb.sv
vvp /tmp/dpi_tb
```

## Camera

Ctrl+C 結束 pattern。選出有 MJPG 1920×1080 的 video node，以下假設 video0。
相機可用 30 fps，程式丟棄已排隊的舊幀。每五秒印出成功解碼並翻頁的平均速率。
這個值不包含相機內部的曝光與排隊延遲。若低於 15，DPI 會重複顯示部分畫面。

```sh
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext
sudo ./dpi camera /dev/video0
```

相機模式只看 LED0、1。因為真實影像與 pattern 不同，LED2 滅、LED3 亮是預期行為。
這個 bitstream 沒有影像回傳或追蹤功能。

## 選用開機啟動

確認手動 camera 成功後，在無桌面環境使用。若裝置不同，先改 dpi.service 的 video0。
相機逾時會退出，由 systemd 重新啟動。

```sh
sudo install -m 755 dpi /usr/local/bin/slither-dpi
sudo install -m 644 dpi.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now dpi.service
journalctl -fu dpi.service
```

切回手動測試前執行 `sudo systemctl disable --now dpi.service`。
