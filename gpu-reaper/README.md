# gpu-reaper

回收沒有好好使用的 GPU：Notebook 佔著 GPU 卻沒在用或使用率偏低時，先警告，接下來 60 分鐘的平均仍不夠就停止它。

「停止」等於在 Notebooks 頁面按停止，設定與 PVC 都保留，使用者可以自己再啟動（例外見「限制」）。
**會消失的是**：記憶體中的變數、**正在執行的程式（包括還在跑的訓練）**，以及沒有存在 PVC 裡的檔案。

## 規則

每 10 分鐘檢查一次，看過去 2 小時：

| 情況 | 要求 |
|---|---|
| 任何時候 | GPU 不能完全沒用（`GPU_UTIL` 最高 5% 以下，且運算引擎沒有動作） |
| 同型號 GPU 已分配 50% 以上 | 平均使用率至少 50% |
| 同型號 GPU 全部分配完 | 平均使用率至少 80% |

* V100、A5000、PRO 6000 各算一組，跨節點合計。離線節點的 GPU 不計入。
* 使用率是這個 Notebook **所有 GPU 的平均**：申請 8 張只用 1 張，平均最多 12.5%。
* 每張 GPU 取 `DCGM_FI_DEV_GPU_UTIL` 與 `DCGM_FI_PROF_GR_ENGINE_ACTIVE` 兩者平均值較高的那個。
* 使用率偏低是指過去 2 小時的平均、**最近 60 分鐘**（`GRACE_MINUTES`）的平均都低於要求。
* 停止前會查**警告後那 60 分鐘**的平均：已達到要求的不停止，之後再偏低會重新警告；太晚才改善、這段平均仍不夠的可能會停止。
  例如警告後先閒置、再一直用到 100%：要求 80% 時最晚約 12 分鐘內要開始，要求 50% 時約 30 分鐘內。平常跑滿的訓練，暫停超過約 25 分鐘（要求 80%）或 60 分鐘（要求 50%）就可能被警告；暫停約 40 或 90 分鐘以上，恢復後仍可能被停止。
* 使用率最低的先處理。停止後空出 GPU，同組要求降低時，其餘的就不再停止。正在停止、刪除中或已不存在的 Pod，GPU 也算空出。
* 只停 Notebook。PyTorchJob（包括 kjob 的工作）等其他種類只列入報告。
* 卡在啟動中（Pending）但已經佔住 GPU 的 Notebook 也會檢查；啟動完成後從頭計時，等待時間不算在使用者頭上，啟動前收到的警告也作廢。
* 啟動完成未滿 2 小時、監控資料缺漏、查詢失敗時都不動作。停止前會再查一次。
* 同組有 GPU 從監控消失，或 Ready 節點回報的 GPU 比節點擁有的少時，**所有人**都不會因使用率偏低而停止，完全沒用的仍會回收。
  報告最後一行（`summary`）的 `unmonitored_nodes` 會列出 GPU 沒有全部回報的 Ready 節點，要檢查該節點的 dcgm-exporter 與 GPU；讀不到 kube-state-metrics 的節點狀態時會寫 `unknown`。
  節點剛離線時這裡是空的，節點恢復、或離線滿 2 小時後，規則會自動恢復。GPU 使用 MIG 或共用（time-slicing）時張數會對不上，不適用。
* 連續超過 30 分鐘符合要求或沒有檢查、改變 `MODE`，要求變得比警告時更高，或 `GRACE_MINUTES` 比警告時縮短，都會重新警告並重新計時。
* 檢查每 10 分鐘一次，所以實際停止是在警告後約 60 到 70 分鐘。

## 設定（`deploy/base/config.env`）

| 變數 | 預設 | 說明 |
|---|---|---|
| `WINDOW_MINUTES` | 120 | 觀察時間，至少 30 |
| `GRACE_MINUTES` | 60 | 警告後多久才停止。事件約 1 小時後會被叢集清掉，不建議更長。也是判斷「最近」使用率的時間 |
| `PRESSURE_RULES` | `50:50,100:80` | `已分配%:要求使用率%`，逗號分隔；空值表示只回收完全沒用的 |
| `GPU_GROUPS` | `V100,A5000,PRO 6000` | 型號名稱包含這段文字就算同一組；其他型號各自一組 |
| `IDLE_UTIL_PERCENT` | 5 | `GPU_UTIL` 不超過這個值視為沒用 |
| `MIN_COVERAGE` | 0.9 | 監控資料至少要有這個比例 |
| `MAX_STOPS_PER_RUN` | 5 | 每次檢查最多停止幾個 |
| `EXEMPT` | 空 | 豁免名單，例如 `m1234567,d0001/nb1`（整個 namespace 或單一 Notebook） |

`MODE` 由套用的目錄決定，不要改 `config.env`：`deploy/base` 只記錄（沒有寫入權限）、`deploy/warn` 只警告、`deploy/enforce` 警告後停止。

## 上線前回測

不必部署，直接用 Prometheus 的歷史資料計算會停掉誰。可以用同樣的環境變數試不同設定：

```bash
PRESSURE_RULES=50:50,100:80 python3 gpu-reaper/backtest.py http://<prometheus>:<port> 7
```

`GRACE_MINUTES` 要是 10 的倍數。回測不會把停止後空出的 GPU 算進去，所以使用率偏低的停止次數是偏高的估計；同一個 Notebook 之後又符合條件會再算一次。釋出時數只計仍符合停止條件的時間，並假設使用者沒有重開。

## 安裝

需要 0.8.1 以上的 image（0.8.0 的 gpu-reaper 有已知問題，不要用來開 warn 或 enforce）。它不包含在 `kubectl apply -k deploy` 裡，要另外安裝。每一步先看內容，再另外執行 apply。

1. 只出報告：看過 `kubectl kustomize gpu-reaper/deploy/base`，再執行 `kubectl apply -k gpu-reaper/deploy/base`
2. 看報告（只保留最近 3 次，更早的用回測查）：`kubectl -n gpu-reaper logs -l app=gpu-reaper --tail=-1 | grep would_warn`
3. 公告使用者（預設沒有豁免任何人，`EXEMPT` 是空的）：警告在 Notebook 詳細頁的 EVENTS 分頁，列表上看不到。
   叢集有 Kyverno 的 Enforce 政策時，先用 `kubectl get policyreport -A` 找出不符合政策的 Notebook，修正或通知擁有者。
4. 只警告：`kubectl diff -k gpu-reaper/deploy/warn`，再執行 `kubectl apply -k gpu-reaper/deploy/warn`
   只警告期間，仍不符合要求的 Notebook 每 60 到 70 分鐘會再收到一次警告。
   只出報告時沒有讀取 Notebook 的權限，看不出哪些無法停止；到這一步才會在報告中看到（見「限制」）。
5. 正式執行：`kubectl diff -k gpu-reaper/deploy/enforce`，再執行 `kubectl apply -k gpu-reaper/deploy/enforce`
   報告的 `warnings` 是同一個 Pod 被警告的次數。正式執行後次數仍一直增加的，可能是時忙時閒的工作（見「限制」）。

從 0.8.0 升級：先照下面「停用」暫停並中止檢查，套用步驟 1 的新版後恢復，再繼續步驟 2。0.8.0 留下的警告會作廢並重新警告。

`warn`、`enforce` 時不要另外手動建立 Job；同時執行兩個檢查時，可能多停。

停用：

```bash
kubectl -n gpu-reaper patch cronjob gpu-reaper -p '{"spec":{"suspend":true}}'
kubectl -n gpu-reaper delete job --all        # 中止正在執行的那一次
```

恢復用同一個 patch 指令，改成 `"suspend":false`；重新 apply **不會**自動恢復。
退回只報告：先照上面停用，再執行 `kubectl delete clusterrolebinding,clusterrole gpu-reaper-write`，套用 `deploy/base`，最後恢復。

## 限制

* 警告是 Notebook 上的 Kubernetes 事件，不會寄信，約 1 小時後消失。停止時間與原因留在 Notebook 的 `gpu-reaper/stopped-reason` 註記（詳細頁的 YAML 分頁）；
  開頭的停止時間是 UTC，比台灣時間早 8 小時，警告時間則是台灣時間。
* 時忙時閒的工作可能一再被警告卻不會停止，即使長期平均低於要求，因為警告後那 60 分鐘的平均達到要求。例如要求 50% 時，一直重複跑 40 分鐘、停 45 分鐘；要求 80% 時，同一個工作會被停止。
  同組已分配的比例一直在 50% 或 100% 上下變動時也一樣。
* 在政策改為 Enforce 之前啟動、又不符合政策的 Notebook，停止後可能無法再啟動。
* 有些 Notebook 會被叢集的 admission webhook 拒絕修改（例如規格裡直接寫了 NFS，而 webhook 不允許 gpu-reaper 的帳號修改）。這種無法停止，也不會警告使用者；
  報告中 `action` 是 `error:` 加上拒絕原因，該次 Job 會標為失敗，需要管理員處理。
* 分不出「程式寫得差」和「本來就用不滿 GPU 的工作」（例如 CPU 前處理、小模型推論）；需要的話用 `EXEMPT`。
* 能修改自己 Notebook 註記的人可以延後回收。

## 測試

```bash
python3 -m unittest discover -s gpu-reaper/tests      # 或在 repo 根目錄跑 python -m pytest -q
```
