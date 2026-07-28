import os
import json
import shutil
import subprocess
import tempfile
from typing import List
from Bio.PDB import MMCIFParser, PDBIO
import numpy as np



def cif_to_pdb(input_cif, output_pdb):
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("protein", input_cif)

    io = PDBIO()
    io.set_structure(structure)
    io.save(output_pdb)


def write_a3m(msa_seqs: List[str], input_seq: str, path: str):

    with open(path, "w") as f:
        f.write(">query\n")
        f.write(input_seq + "\n")

        for i, seq in enumerate(msa_seqs):
            f.write(f">msa_{i}\n")
            f.write(seq + "\n")


def get_protenix_binary(binary=None):
    resolved = binary or os.environ.get("PROTENIX_BIN") or shutil.which("protenix")
    if not resolved:
        raise FileNotFoundError(
            "Protenix executable not found; pass --protenix-bin or set PROTENIX_BIN"
        )
    return resolved


def build_protenix_pred_cmd(
    json_path,
    fold_dir,
    folding_seed,
    sample=1,
    protenix_bin=None,
):
    return [
        get_protenix_binary(protenix_bin),
        "pred",
        "-i",
        json_path,
        "-o",
        fold_dir,
        "-e",
        str(sample),
        "-s",
        str(folding_seed),
        "-d",
        os.environ.get("PROTENIX_DTYPE", "bf16"),
        "-n",
        os.environ.get("PROTENIX_MODEL_NAME", "protenix_base_default_v1.0.0"),
        "--use_msa",
        "true",
        "--use_template",
        "false",
        "--use_default_params",
        "true",
    ]


def protenix_env(checkpoint_path=None, root_dir=None):
    env = os.environ.copy()
    if root_dir:
        env["PROTENIX_ROOT_DIR"] = root_dir
    if checkpoint_path:
        env["PROTENIX_CHECKPOINT_PATH"] = checkpoint_path
    return env


def print_protenix_debug(cmd, env):
    protenix_root = env.get("PROTENIX_ROOT_DIR")
    checkpoint_path = env.get("PROTENIX_CHECKPOINT_PATH")
    print("[protenix debug] command: " + " ".join(cmd), flush=True)
    print(
        "[protenix debug] env: "
        f"PROTENIX_ROOT_DIR={protenix_root} "
        f"PROTENIX_CHECKPOINT_PATH={checkpoint_path} "
        f"PROTENIX_BIN={cmd[0]}",
        flush=True,
    )
    print(
        "[protenix debug] repro: "
        f"PROTENIX_ROOT_DIR={protenix_root} "
        f"PROTENIX_CHECKPOINT_PATH={checkpoint_path} "
        + " ".join(cmd),
        flush=True,
    )



def run_tmalign(pred_pdb, gt_pdb):

    cmd = ["TMalign", pred_pdb, gt_pdb]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True
    )

    for line in result.stdout.split("\n"):
        if "RMSD=" in line:
            rmsd = float(line.split("RMSD=")[1].split(",")[0].strip())
            return rmsd

    raise RuntimeError("RMSD not found in TM-align output")


def fold_msa(
    select_ids: List[int],
    mask_ids: List[int],
    msa_seqs: List[str],
    input_seq: str,
    gt_path: str,
    rmsd_threshold,
    a3m_save_path="",
    pdb_save_path="",
    folding_seed=101,
):
    time_str = datetime.now().strftime("%Y%m%d%H%M%S")
    rmsd_min, rmsd_max = rmsd_threshold[0], rmsd_threshold[1]
    if(rmsd_max > (rmsd_min + 0.3)):
        rmsd_max = rmsd_min + 0.3

    if(len(select_ids) > 0):
        selected_msa = [msa_seqs[i] for i in select_ids]
    else:
        selected_msa = msa_seqs

    if(len(mask_ids) > 0):

        masked_msa = []
        for seq in selected_msa:
            seq_list = list(seq)  
            for idx in mask_ids:
                if idx < len(seq_list):  
                    seq_list[idx] = 'X'
            masked_msa.append("".join(seq_list))
    else:
        masked_msa = selected_msa


    with tempfile.TemporaryDirectory() as tmpdir:

        msa_path = os.path.join(tmpdir, "input.a3m")
        json_path = os.path.join(tmpdir, "task.json")
        fold_dir = os.path.join(tmpdir, "fold")

        os.makedirs(fold_dir, exist_ok=True)

        write_a3m(masked_msa, input_seq, msa_path)

        task_name = "tmp_task"

        json_content = [
            {
                "name": task_name,
                "covalent_bonds": [],
                "sequences": [
                    {
                        "proteinChain": {
                            "count": 1,
                            "sequence": input_seq,
                            "modifications": [],
                            "unpairedMsaPath": msa_path,
                        }
                    }
                ],
            }
        ]

        with open(json_path, "w") as f:
            json.dump(json_content, f, indent=2)

     
        cmd = build_protenix_pred_cmd(json_path, fold_dir, folding_seed)

        env = protenix_env()
        print_protenix_debug(cmd, env)
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
        )
        if result.stdout:
            print(result.stdout, end="")
        if result.returncode != 0:
            if result.stderr:
                print(result.stderr, end="")
            raise subprocess.CalledProcessError(
                result.returncode,
                cmd,
                output=result.stdout,
                stderr=result.stderr,
            )

        cif_file = os.path.join(
            fold_dir,
            task_name,
            f"seed_{folding_seed}",
            "predictions",
            f"{task_name}_sample_0.cif",
        )

        if not os.path.exists(cif_file):
            raise RuntimeError("CIF file not produced")

  
        pred_pdb = os.path.join(tmpdir, "pred.pdb")

        cif_to_pdb(cif_file, pred_pdb)


        rmsd = run_tmalign(pred_pdb, gt_path)

        

        if((rmsd >= rmsd_min) and (rmsd <= rmsd_max)):
            print(f"[fold Success] RMSD = {rmsd} vs threshold = [{rmsd_min}, {rmsd_max}]")

            if(len(a3m_save_path) > 0):
                shutil.copy(msa_path, a3m_save_path)
            if(len(pdb_save_path) > 0):
                shutil.copy(pred_pdb, pdb_save_path)

            return True, a3m_save_path, pdb_save_path
        else:
            print(f"[fold Failed] RMSD = {rmsd} vs threshold = [{rmsd_min}, {rmsd_max}]")
            return False, None, None




def fold_msa_simple(
    msa_seqs: List[str],
    input_seq: str,
    baseline_path: str,
    a3m_save_path="",
    pdb_save_path="",
    folding_seed=101,
    protenix_bin=None,
    protenix_checkpoint_path=None,
    protenix_root_dir=None,
):


    with tempfile.TemporaryDirectory() as tmpdir:

        msa_path = os.path.join(tmpdir, "input.a3m")
        json_path = os.path.join(tmpdir, "task.json")
        fold_dir = os.path.join(tmpdir, "fold")

        os.makedirs(fold_dir, exist_ok=True)

        write_a3m(msa_seqs, input_seq, msa_path)

        task_name = "tmp_task"

        json_content = [
            {
                "name": task_name,
                "covalent_bonds": [],
                "sequences": [
                    {
                        "proteinChain": {
                            "count": 1,
                            "sequence": input_seq,
                            "modifications": [],
                            "unpairedMsaPath": msa_path,
                        }
                    }
                ],
            }
        ]

        with open(json_path, "w") as f:
            json.dump(json_content, f, indent=2)

        cmd = build_protenix_pred_cmd(
            json_path,
            fold_dir,
            folding_seed,
            protenix_bin=protenix_bin,
        )

        env = protenix_env(protenix_checkpoint_path, protenix_root_dir)
        print_protenix_debug(cmd, env)
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
        )
        if result.stdout:
            print(result.stdout, end="")
        if result.returncode != 0:
            if result.stderr:
                print(result.stderr, end="")
            raise subprocess.CalledProcessError(
                result.returncode,
                cmd,
                output=result.stdout,
                stderr=result.stderr,
            )

        cif_file = os.path.join(
            fold_dir,
            task_name,
            f"seed_{folding_seed}",
            "predictions",
            f"{task_name}_sample_0.cif",
        )

        if not os.path.exists(cif_file):
            raise RuntimeError("CIF file not produced")

        pred_pdb = os.path.join(tmpdir, "pred.pdb")

        cif_to_pdb(cif_file, pred_pdb)

        rmsd = run_tmalign(pred_pdb, baseline_path)

        
        print(f"[fold Success] RMSD = {rmsd}")

        if(len(a3m_save_path) > 0):
            shutil.copy(msa_path, a3m_save_path)
        if(len(pdb_save_path) > 0):
            shutil.copy(pred_pdb, pdb_save_path)

        return rmsd, a3m_save_path, pdb_save_path


def fold_msa_multi(
    msa_seqs: List[str],
    input_seq: str,
    gt_path: List[str],
    a3m_save_path="",
    pdb_save_path="",
    folding_seed=101,
):

    with tempfile.TemporaryDirectory() as tmpdir:

        msa_path = os.path.join(tmpdir, "input.a3m")
        json_path = os.path.join(tmpdir, "task.json")
        fold_dir = os.path.join(tmpdir, "fold")

        os.makedirs(fold_dir, exist_ok=True)

        write_a3m(msa_seqs, input_seq, msa_path)

        task_name = "tmp_task"

        json_content = [
            {
                "name": task_name,
                "covalent_bonds": [],
                "sequences": [
                    {
                        "proteinChain": {
                            "count": 1,
                            "sequence": input_seq,
                            "modifications": [],
                            "unpairedMsaPath": msa_path,
                        }
                    }
                ],
            }
        ]

        with open(json_path, "w") as f:
            json.dump(json_content, f, indent=2)

        cmd = build_protenix_pred_cmd(json_path, fold_dir, folding_seed)

        env = protenix_env()
        print_protenix_debug(cmd, env)
        subprocess.run(cmd, check=True, env=env)

        cif_file = os.path.join(
            fold_dir,
            task_name,
            f"seed_{folding_seed}",
            "predictions",
            f"{task_name}_sample_0.cif",
        )

        if not os.path.exists(cif_file):
            raise RuntimeError("CIF file not produced")

        pred_pdb = os.path.join(tmpdir, "pred.pdb")

        cif_to_pdb(cif_file, pred_pdb)

        rmsds = []
        for gt in gt_path:
            rmsd_i = run_tmalign(pred_pdb, gt)
            rmsds.append(rmsd_i)

        rmsd = np.mean(rmsds)
    
        print(f"[fold Success] RMSD = {rmsd}")

        if(len(a3m_save_path) > 0):
            shutil.copy(msa_path, a3m_save_path)
        if(len(pdb_save_path) > 0):
            shutil.copy(pred_pdb, pdb_save_path)

        return rmsd, a3m_save_path, pdb_save_path


