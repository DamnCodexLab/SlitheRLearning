# 在 FPGA 上找蛇：相機 → Pi → FPGA → policy → 伺服

電腦不在迴圈裡。Pi 只轉送相機的 JPEG，其餘全部在 Nexys A7-100T 上。

```text
ethernet_rx → jpeg → pixels → planes ⇄ processor ⇄ dwc_usb → 8 顆伺服
收封包        解壓縮  分色、     512 格   關節、       policy、步態
                     轉場地座標 同時運算  observation  (fpga/dwc)
                                   └── display ──┘ → VGA 螢幕（給人看的，走路不需要它）
```

| 檔案 | 工作 | 做法 |
| --- | --- | --- |
| `pixels.sv` | 每個時脈處理一對像素：判斷是不是蛇的綠色、頭的紅膠帶或目標圓片的顏色，同時算出它在地板上的位置 | 管線，不存畫面，不用 DDR2 |
| `planes.sv` | 地板 512 × 320 格，每格 5 mm。膨脹、侵蝕、取出一塊、沿身體一步步走，並算格數與座標和 | 一個時脈處理一整列 512 格，一張約 4 µs |
| `processor.sv` | 軟核 MicroBlaze V，跑 `firmware/` | 只下指令，以及每張畫面約 200 個數字的浮點運算 |
| `display.sv` | VGA 800 × 600、60 Hz：地板的俯視圖，上面是最後一張完整畫面的三種顏色格子，加上韌體放的點和圈 | 指令掃過每一列時順便抄一份，不佔運算時間；相機畫面本身沒有存，所以不顯示 |
| `firmware/snake.hpp` | 沿身體的中線、8 個關節、80 或 87 維 observation、目標圓片、沿路網到圓片的 waypoint | 電腦上測的也是同一份 |
| `export.py` | 由校正檔產生查表、`config.hpp`，並編譯韌體 | |
| `scene.py`, `test_cv.py`, `*_tb.sv` | 合成畫面與測試 | |

這裡不引用其他資料夾的程式，例外有兩個：`export.py` 取用 `fpga/dwc` 的 policy 電路和
`fpga/ethernet` 的 `ethernet_rx.sv`，`test_cv.py` 和 `inference/`、`training/` 比對。
`jpeg.sv` 和 `fpga/ethernet` 的只差在輸出（每色 8 bits）。相機校正檔讀自 `inference/calibration/`。

## 和 inference/tracker.py 的差別

- 只用綠色找身體，不用深色伺服，所以黑膠帶不會影響它。
- 尾巴的線不用來分頭尾。出發前看頭上的紅膠帶，看錯就按左鍵對調；出發後維持不變。
- 場地邊框的四角不會自動跟著膠帶修正。相機動過就要重新校正、重新 build。
- 一次處理一張，處理中到達的畫面略過。

## 1. Build

相機或場地動過，先重新校正。

```powershell
python -m scripts.camera.arena --camera Innomaker
python -m fpga.cv_process.export models/<run>/model.npz fpga/cv_process/runs/<name>
Set-Location fpga\cv_process\runs\<name>
vivado.bat -mode batch -source build.tcl      # 約 8 分鐘
vivado.bat -mode batch -source program.tcl    # 寫進 flash，會蓋掉原本的設計
```

`model.npz` 要由對應的 80 或 87 維模型蒸餾，見 [dwc](../dwc/README.md)。`vivado` 要在 PATH 上。
校正時的相機設定要和 Pi 上相同，相機也不能移動。

前 76 維沿用原本的觀測。接著 4 維依序是最新有效影格的第一節 CPG 相位正弦、餘弦，
以及八個關節的中心沿當前 heading 向前、向左的位移（公尺）。從該影格的讀取時間回推一秒，
取當時或之前最後一張有效影格作起點。歷史不足一秒就用第一張，只有一張時位移為零。
87 維模型再加上從身體中心向右至向左每隔 30° 到膠帶或外框的距離，上限為 60 公分。

## 2. Pi

照 [fpga/ethernet](../ethernet/README.md#2-pi) 安裝 `sender`。相機預設顏色太淡，先把飽和度調到和電腦上一樣：

```sh
v4l2-ctl -d /dev/video0 --set-ctrl=saturation=110
sudo ./sender camera eth0 /dev/video0
```

## 3. 走

伺服接線與開關 0–7 的檢查見 [dwc](../dwc/README.md#2-wire-the-servos)。

| 按鍵、LED | 意思 |
| --- | --- |
| 中鍵 | 出發、停止。沒看到蛇、沒看到圓片或找不到路時不會出發。每張畫面讀一次，按住約 0.2 秒 |
| 左鍵 | 停止時對調頭尾 |
| LD0–7 | 伺服訊號 |
| LD8 | 閃爍：畫面持續進來 |
| LD9 | 這張畫面找到蛇 |
| LD10 | 行進中 |
| LD11 | 上一張畫面壞掉 |
| LD12–15 | 剩下的 waypoint 數（含圓片）；全暗：沒看到圓片或沒有路 |

目標是公文袋剪的圓片，放哪裡都可以；出發前每張畫面重找圓片和路，出發後目標固定。到達圓片或 3 秒沒看到蛇就停。碰到膠帶或邊界不會停，要有人看著。

出發前用 USB 線看它找到什麼（1 Mbaud 文字，每張一行）：

```sh
python -m serial.tools.miniterm COM5 1000000
```

`S` 是找到、`N` 是沒有，接著是處理時間（ms）、heading（mrad）、8 個關節的 x y（mm，頭在前，原點在左下角）、
剩下的 waypoint 數（0：沒有圓片或沒有路）、圓片的 x y（mm）。

VGA 螢幕上看到的（黑底是邊框外 20 cm，深灰是場地，3 個點是 1 cm）：

| 畫面上 | 意思 |
| --- | --- |
| 深綠、紅、橘黃的色塊 | 電路判成蛇身、頭上紅膠帶、圓片的格子，就是找蛇用的那一份 |
| 白點、黃點 | 8 個關節，黃的是頭 |
| 紫色的一排點 | 從蛇的中心往 heading 方向 20 cm |
| 綠圈 | 剩下的 waypoint（半徑 10 cm）和圓片（半徑 5 cm）；沒有圈：沒看到圓片或沒有路 |
| 木色的線 | 木條。不是看到的，是地圖上的位置，寬度是 policy 以為的 2 cm |

## 測試

```sh
python -m unittest fpga.cv_process.test_cv
```

