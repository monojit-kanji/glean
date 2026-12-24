# §32 E1 final configuration (frozen 2026-12-24T13:00:46, commit 520da2a89469); nothing below changes after this file

Methods scored once each on triviaqa_e1 (§32.5): GLEAN-5k (`mllm_g5k`, existing), R-5k (`mllm_r5k`, new),
SAPLMA-5k (`mllm_probes5k/plus_probes:saplma`, existing). All seeds 0-4; checkpoint per seed = best validation AUROC.

**The R-5k validation results affect no decision (§32.1a).** A rerun was allowed only for a technical failure
(crash, NaN, OOM), with the reason logged; reruns: none.

| file | sha256 |
|---|---|
| outputs/mistral-7b-instruct/triviaqa/mllm_r5k/seed0/best.pt | `cb48223d87472c3e16dc5f48cf0638018b88b0bd4c1759877d941513a1047ae3` |
| outputs/mistral-7b-instruct/triviaqa/mllm_r5k/seed0/config.json | `01da487751df366032a811888b525d90caa9a1ca01b4f8d2ea96f0bff6baa3b3` |
| outputs/mistral-7b-instruct/triviaqa/mllm_r5k/seed1/best.pt | `634d8a3910cbcad1451272e06d943de9c2d9cad39e9280edd7ad925d2b63e598` |
| outputs/mistral-7b-instruct/triviaqa/mllm_r5k/seed1/config.json | `01da487751df366032a811888b525d90caa9a1ca01b4f8d2ea96f0bff6baa3b3` |
| outputs/mistral-7b-instruct/triviaqa/mllm_r5k/seed2/best.pt | `2142224989dcfa0c6b08827ba79e6f29adb6f3e017b4ce9a13a3e80598477b02` |
| outputs/mistral-7b-instruct/triviaqa/mllm_r5k/seed2/config.json | `01da487751df366032a811888b525d90caa9a1ca01b4f8d2ea96f0bff6baa3b3` |
| outputs/mistral-7b-instruct/triviaqa/mllm_r5k/seed3/best.pt | `3559b06d5cc669ef41552bc3cdac163a916cb23a70b5e82c36aee0c9147e2568` |
| outputs/mistral-7b-instruct/triviaqa/mllm_r5k/seed3/config.json | `01da487751df366032a811888b525d90caa9a1ca01b4f8d2ea96f0bff6baa3b3` |
| outputs/mistral-7b-instruct/triviaqa/mllm_r5k/seed4/best.pt | `36355fe77836bfb597e9478e4033bdcce02896f754e12569ce96a3db38fd1e40` |
| outputs/mistral-7b-instruct/triviaqa/mllm_r5k/seed4/config.json | `01da487751df366032a811888b525d90caa9a1ca01b4f8d2ea96f0bff6baa3b3` |
| outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed0/best.pt | `8ee975a7dd530e8683a7834beeeb82f7f9f0b2c3e69a2915d87ab44e9800e475` |
| outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed0/config.json | `21c77afa3848ee5c5be37315d2a098a1173128dbf3bc3997e8f152dcb87b8883` |
| outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed1/best.pt | `191802f97bb14e28e291f84afb8e976a799b1bcc5dfe589d2e93a075c731952a` |
| outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed1/config.json | `21c77afa3848ee5c5be37315d2a098a1173128dbf3bc3997e8f152dcb87b8883` |
| outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed2/best.pt | `8a42b10942342960ec0fe7a22d762d0511b8f4b68c7bee60fc6a1dc8ed374584` |
| outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed2/config.json | `21c77afa3848ee5c5be37315d2a098a1173128dbf3bc3997e8f152dcb87b8883` |
| outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed3/best.pt | `b3bcc890f55438eeff23a8980b3f0201af17bc94720d3a1dc643c909cb433b84` |
| outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed3/config.json | `21c77afa3848ee5c5be37315d2a098a1173128dbf3bc3997e8f152dcb87b8883` |
| outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed4/best.pt | `ddc9226ebe132958b4b63dc15dda924d0900c653ed355b3e8d2db3e025e191ac` |
| outputs/mistral-7b-instruct/triviaqa/mllm_g5k/seed4/config.json | `21c77afa3848ee5c5be37315d2a098a1173128dbf3bc3997e8f152dcb87b8883` |
| outputs/mistral-7b-instruct/triviaqa/mllm_probes5k/plus_probes/models.pt | `b8c9ef755c46bdac5e3007560f2ad181630074203660a85e4c07344012c69dc8` |
| outputs/mistral-7b-instruct/triviaqa/mllm_probes5k/plus_probes/val_predictions.csv | `4454f278cdb0961eeb7859a201178bc1b60e45048f30c960b8f8a969b6e32ce2` |
| outputs/mistral-7b-instruct/triviaqa/mllm_probes5k/plus_probes/summary_val.json | `0d9c2bd631b705bd68fad569da4d7d48673d24e6f8533f73660bff0cddea7d5e` |
| outputs/mistral-7b-instruct/triviaqa/mllm_r5k/eval/triviaqa/summary_val.json | `c670d1b94e399dbdc76adad4e753355ca80f44a212bab970230510d4070dd1bd` |
| src/plus/e1.py | `d01cd4404f97b58242a2cda58d7ccec50b9b6d72772a9f9d106e41a89df6babc` |
| src/plus/e1_eff.py | `6c9b7df458bd8e119fa0cadb617a97b10c1d854090381e0fd721ddf3a25cf5ba` |
| scripts/e1_table.py | `5cf4804195cd62f114695f6c418e57d93172d8f4a36ed5c2cda44250e2b76408` |
| docs/fresh_test_ids/triviaqa_e1.json | `ccc12b1e5f8301d778cb74f5f6e91da67c7a30610e45628cf04eebef80c34b82` |
| docs/fresh_test_ids/triviaqa_e1_ids.txt | `73191d1d6e01bf7d92b07197a10ac1a21faccd4543b6d823ab560edd8ae9d2f1` |

Test ids: triviaqa_e1.json ids_sha256 `796b46996f01c2395b3dac8ee551fbfbdddbd57cc2f91d785f337a33b92b5bd4`.

UNSEAL triviaqa_e1 796b46996f01c239
