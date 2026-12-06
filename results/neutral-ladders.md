Neutral-v2 adaptation ladders -- test F1 at threshold 0.5 across WMB (ROUGE-5, n=544) and all 7 WCXB page types (word-F1, n=511). Rung 0 is zero-shot (`neutral_v2_bal_s0_r128` for mini int8, `neutral_v2/ckpt/311m-10-fABC_s0.pt` for base). One seed per rung: indicative, not a claim.

Regenerate: `python tools/render_tables.py`

| board | model | 0 | 25 | 50 | 75 | 100 | 200 | 250 | 400 | 500 | full |
|---|---|---|---|---|---|---|---|---|---|---|---|
| wmb | mini (int8) | 0.8875 | 0.8899 | 0.8880 | — | 0.8938 | — | 0.9002 | — | 0.8991 | — |
| wmb | base | 0.8915 | 0.9012 | 0.9101 | — | 0.9057 | — | 0.9140 | — | 0.9190 | — |
| wcxb-article | mini (int8) | 0.9280 | 0.9422 | 0.9470 | — | 0.9540 | 0.9487 | — | 0.9506 | — | 0.9564 |
| wcxb-article | base | 0.9293 | 0.9449 | 0.9532 | — | 0.9549 | 0.9465 | — | 0.9611 | — | 0.9637 |
| wcxb-collection | mini (int8) | 0.6617 | 0.6002 | 0.6490 | 0.6297 | — | — | — | — | — | — |
| wcxb-collection | base | 0.7303 | 0.6074 | 0.7341 | 0.6774 | — | — | — | — | — | — |
| wcxb-documentation | mini (int8) | 0.9393 | 0.9495 | 0.9513 | — | — | — | — | — | — | 0.9511 |
| wcxb-documentation | base | 0.9590 | 0.9559 | 0.9571 | — | — | — | — | — | — | 0.9544 |
| wcxb-forum | mini (int8) | 0.8200 | 0.8860 | 0.8566 | 0.8631 | — | — | — | — | — | 0.8660 |
| wcxb-forum | base | 0.8057 | 0.8772 | 0.8715 | 0.8860 | — | — | — | — | — | 0.8755 |
| wcxb-listing | mini (int8) | 0.7505 | 0.7472 | 0.7598 | 0.7708 | — | — | — | — | — | — |
| wcxb-listing | base | 0.7814 | 0.7519 | 0.7561 | 0.7918 | — | — | — | — | — | — |
| wcxb-product | mini (int8) | 0.8231 | 0.8174 | 0.8212 | 0.8154 | — | — | — | — | — | — |
| wcxb-product | base | 0.8149 | 0.8282 | 0.8545 | 0.8401 | — | — | — | — | — | — |
| wcxb-service | mini (int8) | 0.8168 | 0.8240 | 0.8260 | 0.8269 | 0.8207 | — | — | — | — | 0.8222 |
| wcxb-service | base | 0.8133 | 0.8132 | 0.8146 | 0.8218 | 0.8202 | — | — | — | — | 0.8183 |

