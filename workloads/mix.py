from dataclasses import replace
from workloads.format import Workload, load, save, validate

#mix name, the workloads in data/workloads it is made of, all arriving at 0
SUITE = {
    "mix_resnet50_bert_b1": ["resnet50_b1", "bert_base_s128_b1"],
    "mix_2resnet50_2bert_b1": ["resnet50_b1", "resnet50_b1", "bert_base_s128_b1", "bert_base_s128_b1"],
    "mix_bert_cholesky_lu": ["bert_base_s128_b1", "cholesky_8x512", "lu_8x512"],
}

#same idea for data/heldout, made of its own workloads
HELDOUT = {
    "mix_resnet101_vit_b1": ["resnet101_b1", "vit_b16_b1"],
    "mix_2googlenet_2vit_b1": ["googlenet_b1", "googlenet_b1", "vit_b16_b1", "vit_b16_b1"],
    "mix_vit_cholesky_lu": ["vit_b16_b1", "cholesky_12x384", "lu_10x384"],
}

"""
=>
mix(names, parts): parts = [(workload, when it arrives)]
    error if the parts have diff precisions
    for each part:
        give its kernel new ids after the ones already there
        change their deps to the new ids
        add the part's arrival time to their arrival times
    put all k in one workload and validate it

"""

def mix(name, parts):
    if len({w.dtype_bytes for w, _ in parts}) != 1:
        raise ValueError("all parts need the same dtype_bytes")
    kernels = []
    for w, arrival_ns in parts:
        new_id = {k.id: len(kernels) + i for i, k in enumerate(w.kernels)}
        kernels += [replace(k, id=new_id[k.id], deps=tuple(new_id[d] for d in k.deps),
                            arrival_ns=arrival_ns + k.arrival_ns) for k in w.kernels]
    out = Workload(name=name, source="mix", dtype_bytes=parts[0][0].dtype_bytes, kernels=tuple(kernels))
    validate(out)
    return out


if __name__ == "__main__":
    for folder, suite in [("data/workloads", SUITE), ("data/heldout", HELDOUT)]:
        for name, members in suite.items():
            w = mix(name, [(load(f"{folder}/{m}.json"), 0.0) for m in members])
            save(w, f"{folder}/{name}.json")
            print(f"{w.name}: {len(members)} requests, {len(w.kernels)} kernels -> {folder}/{name}.json")