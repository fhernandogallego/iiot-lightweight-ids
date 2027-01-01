# Replication on IoT-23 (Tables 8 and 9)

Scripts 21 to 24 repeat the normal-traffic audit and the fixed-test control on packet captures from IoT-23 (Garcia, Parmisano and Erquiaga, 2020, https://doi.org/10.5281/zenodo.4743746, CC BY 4.0). No traffic is included here.

## Criteria

These notes translate the rules recorded in Spanish during the work. The dominance rule was written before reading the packets. The fixed-test rule was written after the dominance result and before training any model.

* Dominance. In the three benign captures together, the three largest connection keys hold at least 50% of the normal rows after deduplication, and a larger share than before it.
* Fixed test. With both TCP counters available and averaged over five seeds, the baseline flags at least 50% of the target rows, adding the second key at least halves that count, and resampling the same number of normal rows reduces it by less than 10%.
* All four analyses are reported whatever their result.

Results: the dominance rule was met (60.7% of packets, 73.7% of rows). The fixed-test rule was met for Somfy and not met for Hue, Echo or the joint analysis. The fold check of script 23 and script 24 are exploratory and were designed after seeing those results.

An earlier extraction restarted the TCP numbering at each daily Somfy file and accepted packets sent after the end of their Zeek flow. Both departed from the written rules. We corrected them and repeated every analysis. The outcome of each criterion did not change.

## Captures

Download the individual scenarios from https://www.stratosphereips.org/datasets-iot23 and keep the published folder names (about 760 MB).

* Benign: CTU-Honeypot-Capture-4-1 (Philips Hue), 5-1 (Amazon Echo) and 7-1 (Somfy, six files).
* Attacks: CTU-IoT-Malware-Capture-3-1, 8-1, 20-1, 21-1, 34-1 and 42-1. Each one needs its pcap file and bro/conn.log.labeled. They were chosen only for their small size.
* The published folders of other scenarios contain extra pcap files. Keep only the main capture of each scenario.

## Commands

    python 21_iot23_packets.py --data iot23 --out iot23_packets --jobs 4
    python 22_iot23_support.py --packets iot23_packets --out iot23_support.json
    python 23_iot23_control.py --packets iot23_packets --set Somfy --out iot23_Somfy.json --jobs 4
    python 24_iot23_pairs.py --packets iot23_packets --set Somfy --out iot23_pairs_Somfy.json --jobs 4

Repeat script 23 with Hue, Echo and All, and script 24 with Hue and Echo. For the exploratory fold check, use --seeds 0 and run script 23 separately for each additional test fold (--fold 1 through --fold 4 for each device, --fold 1 through --fold 3 for All). Use a different --out path for every run. Compare against seed 0 of fold 0. For All, --fold 4 leaves just one training row in each of two classes, DDoS and PartOfAHorizontalPortScan. Stratified subsampling for feature ranking requires at least two rows per class, so this split is unavailable. Keep 02_prepare.py and 04_benchmark.py in the same folder. The reported runs used Python 3.10, scikit-learn 1.7.2 and LightGBM 4.6.0.

## Extraction

* One row per packet with the Edge-IIoTset packet fields. Addresses, ports, times, checksums and payloads are used only to build keys, labels and protocol fields.
* tcp.seq and tcp.ack are relative to each connection and direction, as in Wireshark, and continue across the files of a scenario. tcp.ack is zero when the ACK flag is not set.
* udp.time_delta is omitted. DNS names are replaced by their length. HTTP fields are read from the packet where a message starts, without reassembly.
* Keys are unordered address and port pairs for TCP, the address pair and the lower port for UDP, and the address pair for other traffic. The scenario name is part of the key.
* A packet takes the label of the Zeek flow with the same endpoints whose time window contains it, with a tolerance of 1 ms. If several flows qualify, the last one to start is used. Packets outside every flow are dropped from the attack captures (90,849 of 879,364).
* The Somfy captures record most packets twice. Counting consecutive copies less than 5 ms apart once changes the initial share of the three largest keys from 60.7% to about 68%.

## Aggregate tables

These three files are distributed with the supplement of the article, not with the code repository.

* iot23_support.csv holds packets, rows, keys and shares before and after deduplication, with and without the two TCP counters.
* iot23_fixed_test.csv holds 560 fits. Table 9 uses the 320 with fold 0: four analyses, four exclusions, four training conditions and five seeds. The other 240 use folds 1 to 4 with seed 0, without the joint analysis on fold 4. target_fp counts false positives in the held-out key and other_fp those in the remaining normal test rows. Correction columns are filled only for the added key.
* iot23_pairs.csv holds the exploratory pairs. added is the rank of the key returned to training (0 for none), held_out the rank of the evaluated key and repetition the grouped fold and seed.
