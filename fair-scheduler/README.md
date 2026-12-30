# fair-scheduler

GPU PyTorchJob 的公平排程器：在有開啟的 namespace 裡，新建的 GPU PyTorchJob 會先排隊（suspend），由排程器依各 namespace 最近的 GPU 用量決定誰先跑。

## 緊急：讓所有排隊中的 job 立刻開始

排程器壞掉、又沒空處理時，先跑這兩行（不需要先修好任何東西）：

```bash
# 1. 新 job 不再排隊（webhook 設定刪掉後，PyTorchJob 照原本方式建立）
kubectl delete mutatingwebhookconfiguration,validatingwebhookconfiguration fair-scheduler
# 2. 放行所有已經在排隊的 job
kubectl get pytorchjobs -A -o json | python3 -c '
import json,sys
for j in json.load(sys.stdin)["items"]:
    m=j["metadata"]
    if "fair-scheduler/queued-at" in (m.get("annotations") or {}) and (j["spec"].get("runPolicy") or {}).get("suspend"):
        print(m["namespace"], m["name"])' | while read ns n; do
  kubectl patch pytorchjob -n "$ns" "$n" --type=merge -p '{"spec":{"runPolicy":{"suspend":false}}}'
done
```

就算什麼都不做，系統也設計成不會擋人：

| 壞掉的東西 | 結果 |
|---|---|
| webhook 掛掉、逾時、憑證過期 | `failurePolicy: Ignore`，job 直接建立、不排隊 |
| 排程器掛掉或一直出錯 | 心跳超過 2 分鐘沒更新，webhook 不再讓新 job 排隊；已排隊的 job 要用上面第 2 行放行 |
| Prometheus 查不到 | 用上次算出的用量繼續排程 |

## 規則

1. 只管 GPU PyTorchJob；Notebook、CPU-only job 和其他種類不排隊（但 GPU 用量都會算進 priority）。
2. 第一層選 namespace：`F = 2^(-U/S)`，U 是該 namespace 佔全部用量的比例（半衰期 5 天的卡·小時，加上目前佔用的 GPU × 24 小時），每個 namespace 的 S 相同。F 越高越先。
3. 第二層選 job：同一個 namespace 內先看 label `kjob/priority`（high／normal／low，預設 normal），再看排隊時間。
4. GPU 種類、節點、taint、namespace quota 都放得下才放行；放不下就跳過，讓後面的先跑。
   用 PodDefault 的 toleration 開通受限節點的 namespace，排程器會把符合的 PodDefault toleration 一併算進去
   （排隊中的 job 還沒有 Pod，這些 toleration 不在 job 的內容裡）。
5. 正在跑的 job 一律不動。佔著 GPU 卻使用率偏低的 Notebook 由另外安裝的 [gpu-reaper](../gpu-reaper/README.md) 處理，它也不會停止 job。

## 安裝與開啟

```bash
kubectl apply -k deploy                 # 在 repo 根目錄：狀態服務 + fair-scheduler（只裝排程器：kubectl apply -k fair-scheduler）
kubectl -n fair-scheduler rollout status deploy/fair-scheduler deploy/fair-scheduler-webhook
kubectl label ns <namespace> fair-scheduler/enabled=true        # 開啟一個 namespace
kubectl label ns <namespace> fair-scheduler/enabled-             # 關閉
```

## 查看狀態

```bash
kubectl -n fair-scheduler logs deploy/fair-scheduler --tail=50
kubectl -n fair-scheduler get cm fair-scheduler-state -o jsonpath='{.data.status}' | python3 -m json.tool
kubectl get pytorchjobs -A -o custom-columns='NS:.metadata.namespace,NAME:.metadata.name,SUSPEND:.spec.runPolicy.suspend,POS:.metadata.annotations.fair-scheduler/position,WHY:.metadata.annotations.fair-scheduler/reason'
kubectl get events -A --field-selector reason=QueueBypassed       # 沒經過排隊就開始的 job
```

`fair-scheduler-state` 的 `status` 有排隊清單、每個 namespace 的用量與 F、上一輪放行的 job。

排程器和 webhook 跑 image `markjiang10/kjob-cluster:<版本>`（和 kjob 狀態服務同一個），程式在 image 的 `/app/scheduler`、`/app/webhook`。
改程式要發新版 image 再改 Deployment 的 tag，不能直接改叢集上的檔案。

## 設定（`deploy/scheduler-deployment.yaml` 的 env）

| 變數 | 預設 | 說明 |
|---|---|---|
| `LOOP_SECONDS` | 30 | 排程間隔 |
| `USAGE_REFRESH_SECONDS` | 600 | 多久向 Prometheus 重新取用量 |
| `RUNNING_WEIGHT_HOURS` | 24 | 目前每佔用 1 張 GPU，算成多少卡·小時的用量 |
| `EXCLUDE_NAMESPACES` | `pullimage` | 列 Pod 時略過的 namespace（逗號分隔）；用在堆積大量無 GPU Pod 的 namespace，避免記憶體不足 |
| `GPU_WEIGHTS` | `{}` | GPU 型號權重，例如 `{"NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition": 2}` |

用 `--dry-run` 啟動排程器時只計算、寫 status，不放行也不寫心跳（webhook 因此不會讓任何 job 排隊）。

## 移除

先做上面「緊急」的兩步，再 `kubectl delete -k fair-scheduler`。

## 測試

```bash
python3 -m unittest discover -s fair-scheduler/tests      # 或在 repo 根目錄跑 python -m pytest -q
```
