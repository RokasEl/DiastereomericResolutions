import os
import subprocess
from os import path

import numpy as np


def write_xyz(path, coords, atoms):
    coords = np.asarray(coords).astype(str)
    atoms = np.asarray(atoms).astype(str)
    xyz_str = str(len(coords)) + "\n\n"

    for i in range(len(coords)):
        xyz_str += atoms[i] + " " + " ".join(coords[i]) + "\n"
    with open(path, "w") as f:
        f.write(xyz_str)


def read_xyz(path):
    with open(path) as f:
        lines = (ll for ll in f.read().split("\n"))
    N = int(next(lines))
    comment = next(lines)

    Z = []
    coords = []
    i = 0
    while i < N:
        i += 1
        ll = list(filter(None, next(lines).split()))
        Z.append(ll[0])
        coords.append([ll[1], ll[2], ll[3]])
    return Z, coords, N, comment


def read_mopac_charges(path):
    with open(path) as f:
        lines = f.read().split("\n")
    reading = False
    id_start = "ATOM NO.   TYPE          CHARGE"
    id_stop = "DIPOLE           X         Y         Z       TOTAL"

    charges = []
    for line in lines:
        if "FINAL HEAT OF FORMATION =" in line:
            # print(l)
            ll = list(filter(None, line.split()))
            energies = float(ll[8])
            # print(energies)
        if id_start in line:
            reading = True
            continue
        if id_stop in line:
            break
        if reading:
            ll = list(filter(None, line.split()))
            charges.append(ll[2])
    charges = np.asarray(charges).astype(float)

    reading = False
    id_start = "ATOMIC ORBITAL ELECTRON POPULATIONS"

    s_pop = []

    p_pop_x = []
    p_pop_y = []
    p_pop_z = []

    d_pop_x2_y2 = []
    d_pop_xz = []
    d_pop_z2 = []
    d_pop_yz = []
    d_pop_xy = []

    counter = 0
    for line in lines:
        if id_start in line:
            reading = True
            continue
        if counter == 2 + len(charges):
            break
        if reading:
            if counter > 1:
                ll = list(filter(None, line.split()))
                # print(ll)
                while len(ll) < 11:
                    ll.append("0")
                s_pop.append(ll[2])

                p_pop_x.append(ll[3])
                p_pop_y.append(ll[4])
                p_pop_z.append(ll[5])

                d_pop_x2_y2.append(ll[6])
                d_pop_xz.append(ll[7])
                d_pop_z2.append(ll[8])
                d_pop_yz.append(ll[9])
                d_pop_xy.append(ll[10])
            counter += 1
    s_pop = np.asarray(s_pop).astype(float)

    p_pop_x = np.asarray(p_pop_x).astype(float)
    p_pop_y = np.asarray(p_pop_y).astype(float)
    p_pop_z = np.asarray(p_pop_z).astype(float)

    d_pop_x2_y2 = np.asarray(d_pop_x2_y2).astype(float)
    d_pop_xz = np.asarray(d_pop_xz).astype(float)
    d_pop_z2 = np.asarray(d_pop_z2).astype(float)
    d_pop_yz = np.asarray(d_pop_yz).astype(float)
    d_pop_xy = np.asarray(d_pop_xy).astype(float)
    return (
        charges,
        s_pop,
        p_pop_x,
        p_pop_y,
        p_pop_z,
        d_pop_x2_y2,
        d_pop_xz,
        d_pop_z2,
        d_pop_yz,
        d_pop_xy,
        energies,
    )


def read_mopac_num_atoms(path):
    with open(path) as f:
        lines = f.read().split("\n")
    key = "Empirical Formula:"
    for line in lines:
        if key in line:
            ll = list(filter(None, line.split()))[-2]
            print(line, ll)
            return int(ll)
    raise AssertionError("Empirical formula not found in mopac output")


def split_string(s):
    sub = []
    char = ""
    num = ""
    for letter in s:
        if letter.isdigit():
            if char:
                sub.append(char)
                char = ""
            num += letter
        else:
            if num:
                sub.append(num)
                num = ""
            char += letter
    sub.append(char) if char else sub.append(num)
    return np.asarray(sub)[1::2]


def read_mopac_bonds(path, bo_only=True):
    n_atoms = read_mopac_num_atoms(path)

    with open(path) as f:
        lines = f.read().split("\n")

    reading = False
    id_start = "SIGMA-PI BOND-ORDER MATRIX"

    s_sigma_s_sigma = np.zeros((n_atoms, n_atoms))
    s_sigma_p_sigma = np.zeros((n_atoms, n_atoms))
    s_sigma_d_sigma = np.zeros((n_atoms, n_atoms))
    s_sigma_p_pi = np.zeros((n_atoms, n_atoms))
    s_sigma_d_pi = np.zeros((n_atoms, n_atoms))
    s_sigma_d_dell = np.zeros((n_atoms, n_atoms))

    p_sigma_s_sigma = np.zeros((n_atoms, n_atoms))
    p_sigma_p_sigma = np.zeros((n_atoms, n_atoms))
    p_sigma_d_sigma = np.zeros((n_atoms, n_atoms))
    p_sigma_p_pi = np.zeros((n_atoms, n_atoms))
    p_sigma_d_pi = np.zeros((n_atoms, n_atoms))
    p_sigma_d_dell = np.zeros((n_atoms, n_atoms))

    d_sigma_s_sigma = np.zeros((n_atoms, n_atoms))
    d_sigma_p_sigma = np.zeros((n_atoms, n_atoms))
    d_sigma_d_sigma = np.zeros((n_atoms, n_atoms))
    d_sigma_p_pi = np.zeros((n_atoms, n_atoms))
    d_sigma_d_pi = np.zeros((n_atoms, n_atoms))
    d_sigma_d_dell = np.zeros((n_atoms, n_atoms))

    p_pi_s_sigma = np.zeros((n_atoms, n_atoms))
    p_pi_p_sigma = np.zeros((n_atoms, n_atoms))
    p_pi_d_sigma = np.zeros((n_atoms, n_atoms))
    p_pi_p_pi = np.zeros((n_atoms, n_atoms))
    p_pi_d_pi = np.zeros((n_atoms, n_atoms))
    p_pi_d_dell = np.zeros((n_atoms, n_atoms))

    d_pi_s_sigma = np.zeros((n_atoms, n_atoms))
    d_pi_p_sigma = np.zeros((n_atoms, n_atoms))
    d_pi_d_sigma = np.zeros((n_atoms, n_atoms))
    d_pi_p_pi = np.zeros((n_atoms, n_atoms))
    d_pi_d_pi = np.zeros((n_atoms, n_atoms))
    d_pi_d_dell = np.zeros((n_atoms, n_atoms))

    d_dell_s_sigma = np.zeros((n_atoms, n_atoms))
    d_dell_p_sigma = np.zeros((n_atoms, n_atoms))
    d_dell_d_sigma = np.zeros((n_atoms, n_atoms))
    d_dell_p_pi = np.zeros((n_atoms, n_atoms))
    d_dell_d_pi = np.zeros((n_atoms, n_atoms))
    d_dell_d_dell = np.zeros((n_atoms, n_atoms))

    for line in lines:
        if id_start in line:
            reading = True
            counter = 0

        if "BONDING CONTRIBUTION OF EACH M.O." in line:
            break
        elif "ATOMIC ORBITAL SPIN POPULATIONS" in line:
            break
        elif "(SZ)    =" in line:
            break
        if reading:
            l1 = line[:11]
            l2 = line[11:]
            ll1 = np.asarray(list(filter(None, l1.split())))
            ll2 = np.asarray(list(filter(None, l2.split())))
            # print(l1,l2)

            ll = np.append(ll1, ll2)
            # print(counter,ll)
            if counter == 0 or counter == 3:
                pass
            elif len(ll) == 0:
                counter = 0
            elif counter == 1:
                orb_col = ll
                # print('orb_col',orb_col)
            elif counter == 2:
                ll = line.replace(" ", "")

                # print(l, ll)
                ll = split_string(ll)
                # print(l,ll)
                at_idx_col = ll  # [1::2]
                # print('at_idx_col',at_idx_col)
            else:
                orb_r = ll[0]
                # print(ll)
                at_idx_r = int(ll[2]) - 1
                occs = np.zeros(len(orb_col))
                occs[: len(ll[3:])] = ll[3:]

                for j in range(len(orb_col)):
                    occ = float(occs[j])
                    orb_c = orb_col[j]

                    at_idx_c = int(at_idx_col[j]) - 1
                    # print('xxxx')
                    # print(orb_c,orb_r)
                    # print(at_idx_c,at_idx_r)
                    # print(occ)
                    if orb_r == "S-SIGMA":
                        if orb_c == "S-SIGMA":
                            s_sigma_s_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "P-SIGMA":
                            s_sigma_p_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-SIGMA":
                            s_sigma_d_sigma[at_idx_r, at_idx_c] = occ

                        elif orb_c == "P-PI":
                            s_sigma_p_pi[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-PI":
                            s_sigma_d_pi[at_idx_r, at_idx_c] = occ

                        elif orb_c == "D-DELL":
                            s_sigma_d_dell[at_idx_r, at_idx_c] = occ

                    if orb_r == "P-SIGMA":
                        if orb_c == "S-SIGMA":
                            p_sigma_s_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "P-SIGMA":
                            p_sigma_p_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-SIGMA":
                            p_sigma_d_sigma[at_idx_r, at_idx_c] = occ

                        elif orb_c == "P-PI":
                            p_sigma_p_pi[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-PI":
                            p_sigma_d_pi[at_idx_r, at_idx_c] = occ

                        elif orb_c == "D-DELL":
                            p_sigma_d_dell[at_idx_r, at_idx_c] = occ

                    if orb_r == "D-SIGMA":
                        if orb_c == "S-SIGMA":
                            d_sigma_s_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "P-SIGMA":
                            d_sigma_p_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-SIGMA":
                            d_sigma_d_sigma[at_idx_r, at_idx_c] = occ

                        elif orb_c == "P-PI":
                            d_sigma_p_pi[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-PI":
                            d_sigma_d_pi[at_idx_r, at_idx_c] = occ

                        elif orb_c == "D-DELL":
                            d_sigma_d_dell[at_idx_r, at_idx_c] = occ

                    if orb_r == "P-PI":
                        if orb_c == "S-SIGMA":
                            p_pi_s_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "P-SIGMA":
                            p_pi_p_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-SIGMA":
                            p_pi_d_sigma[at_idx_r, at_idx_c] = occ

                        elif orb_c == "P-PI":
                            p_pi_p_pi[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-PI":
                            p_pi_d_pi[at_idx_r, at_idx_c] = occ

                        elif orb_c == "D-DELL":
                            p_pi_d_dell[at_idx_r, at_idx_c] = occ

                    if orb_r == "D-PI":
                        if orb_c == "S-SIGMA":
                            d_pi_s_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "P-SIGMA":
                            d_pi_p_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-SIGMA":
                            d_pi_d_sigma[at_idx_r, at_idx_c] = occ

                        elif orb_c == "P-PI":
                            d_pi_p_pi[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-PI":
                            d_pi_d_pi[at_idx_r, at_idx_c] = occ

                        elif orb_c == "D-DELL":
                            d_pi_d_dell[at_idx_r, at_idx_c] = occ

                    if orb_r == "D-DELL":
                        if orb_c == "S-SIGMA":
                            d_dell_s_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "P-SIGMA":
                            d_dell_p_sigma[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-SIGMA":
                            d_dell_d_sigma[at_idx_r, at_idx_c] = occ

                        elif orb_c == "P-PI":
                            d_dell_p_pi[at_idx_r, at_idx_c] = occ
                        elif orb_c == "D-PI":
                            d_dell_d_pi[at_idx_r, at_idx_c] = occ

                        elif orb_c == "D-DELL":
                            d_dell_d_dell[at_idx_r, at_idx_c] = occ
            counter += 1
    # print(s_sigma_p_sigma)
    # assert False
    if bo_only:
        out = np.asarray(
            [
                s_sigma_s_sigma,
                s_sigma_p_sigma,
                s_sigma_d_sigma,
                p_sigma_s_sigma,
                p_sigma_p_sigma,
                p_sigma_d_sigma,
                d_sigma_s_sigma,
                d_sigma_p_sigma,
                d_sigma_d_sigma,
                p_pi_p_pi,
                p_pi_d_pi,
                d_pi_p_pi,
                d_pi_d_pi,
                d_dell_d_dell,
            ]
        )
    else:
        out = np.asarray(
            [
                s_sigma_s_sigma,
                s_sigma_p_sigma,
                s_sigma_d_sigma,
                s_sigma_p_pi,
                s_sigma_d_pi,
                s_sigma_d_dell,
                p_sigma_s_sigma,
                p_sigma_p_sigma,
                p_sigma_d_sigma,
                p_sigma_p_pi,
                p_sigma_d_pi,
                p_sigma_d_dell,
                d_sigma_s_sigma,
                d_sigma_p_sigma,
                d_sigma_d_sigma,
                d_sigma_p_pi,
                d_sigma_d_pi,
                d_sigma_d_dell,
                p_pi_s_sigma,
                p_pi_p_sigma,
                p_pi_d_sigma,
                p_pi_p_pi,
                p_pi_d_pi,
                p_pi_d_dell,
                d_pi_s_sigma,
                d_pi_p_sigma,
                d_pi_d_sigma,
                d_pi_p_pi,
                d_pi_d_pi,
                d_pi_d_dell,
                d_dell_s_sigma,
                d_dell_p_sigma,
                d_dell_d_sigma,
                d_dell_p_pi,
                d_dell_d_pi,
                d_dell_d_dell,
            ]
        )

    # print(s_sigma_s_sigma)

    # print(d_dell_s_sigma)

    out = np.swapaxes(out, 0, -1)
    out += np.swapaxes(out, 0, -2)
    out = out / 2.0

    return out


def compute_partial_charges(atom_zs, coordinates, debug=False, scratch="./"):
    mop_path = scratch + "/tmp_mop.mop"
    out_path = scratch + "/tmp_mop.out"
    log_path = scratch + "/tmp_mop.log"

    if not debug:
        if path.exists(mop_path):
            os.remove(mop_path)
        if path.exists(out_path):
            os.remove(out_path)
        if path.exists(log_path):
            os.remove(log_path)

    xyz_list = np.append(
        np.asarray(atom_zs)[:, np.newaxis].astype(str),
        np.asarray(coordinates).astype(str),
        axis=1,
    ).astype(str)
    # print(xyz_list)
    xyz_str = "\n".join([" ".join(x) for x in xyz_list])

    mop_str = ""
    mop_str += "PM7 1SCF GEO-OK MMOK\n"
    mop_str += "\n\n"
    mop_str += xyz_str

    # print(mop_str)
    with open(mop_path, "w") as f:
        f.write(mop_str)
    exec_str = "mopac "
    try:
        # os.environ['']
        mopac_str = exec_str + mop_path + " > " + log_path
        print(mopac_str)
        process = subprocess.Popen(mopac_str, shell=True)
        process.wait()

    except Exception as ex:
        print("mopac failed with exception: ", ex)
        raise ex
    if process.returncode != 0:
        print("Mopac failed with return code: ", process.returncode)
        raise Exception("Mopac failed")
    (
        charges,
        s_pop,
        p_pop_x,
        p_pop_y,
        p_pop_z,
        d_pop_x2_y2,
        d_pop_xz,
        d_pop_z2,
        d_pop_yz,
        d_pop_xy,
        energies,
    ) = read_mopac_charges(out_path)

    return (
        charges,
        s_pop,
        p_pop_x,
        p_pop_y,
        p_pop_z,
        d_pop_x2_y2,
        d_pop_xz,
        d_pop_z2,
        d_pop_yz,
        d_pop_xy,
        energies,
    )


def pm7_compute_bonds(Z, Co, debug=False, scratch="./"):
    mop_path = scratch + "/tmp_mop.mop"
    out_path = scratch + "/tmp_mop.out"
    log_path = scratch + "/tmp_mop.log"

    if not debug:
        if path.exists(mop_path):
            os.remove(mop_path)
        if path.exists(out_path):
            os.remove(out_path)
        if path.exists(log_path):
            os.remove(log_path)

    xyz_list = np.append(
        np.asarray(Z)[:, np.newaxis].astype(str), np.asarray(Co).astype(str), axis=1
    ).astype(str)
    # print(xyz_list)
    xyz_str = "\n".join([" ".join(x) for x in xyz_list])

    mop_str = ""
    mop_str += "PM7 1SCF GEO-OK MMOK VECTORS PI BONDS DENSITY\n"
    mop_str += "\n\n"
    mop_str += xyz_str

    # print(mop_str)
    with open(mop_path, "w") as f:
        f.write(mop_str)
    exec_str = "mopac "
    try:
        # os.environ['']
        mopac_str = exec_str + mop_path + " > " + log_path
        process = subprocess.Popen(mopac_str, shell=True)
        process.wait()

    except Exception as ex:
        print("mopac failed with exception: ", ex)
        raise ex
    bond_order = read_mopac_bonds(out_path)

    return bond_order


def get_dipole(lines):
    for i in np.arange(len(lines)):
        if (
            "****************************** DIPOLE ******************************"
            in lines[i]
        ):
            out = np.asarray(list(filter(None, lines[i + 11].split())))[:-1]
            out = out.astype(float)

            return out


def get_alpha(lines):
    for i in np.arange(len(lines)):
        if "Average Polarizability from:     H.o.F         Dipole" in lines[i]:
            out = np.asarray(list(filter(None, lines[i + 2].split())))[:-1]
            out = out.astype(float)
            return out


def compute_partial_charges_from_xyz(xyz_path, **kwargs):
    Z, Co, _, _ = read_xyz(xyz_path)
    (
        charges,
        s_pop,
        p_pop_x,
        p_pop_y,
        p_pop_z,
        d_pop_x2_y2,
        d_pop_xz,
        d_pop_z2,
        d_pop_yz,
        d_pop_xy,
        energies,
    ) = compute_partial_charges(Z, Co, **kwargs)
    return (
        charges,
        s_pop,
        p_pop_x,
        p_pop_y,
        p_pop_z,
        d_pop_x2_y2,
        d_pop_xz,
        d_pop_z2,
        d_pop_yz,
        d_pop_xy,
        energies,
    )


def pm7_relax_to_pdb(Z, Co, debug=False, scratch="./"):
    mop_path = scratch + "/tmp_mop.mop"
    out_path = scratch + "/tmp_mop.out"
    log_path = scratch + "/tmp_mop.log"

    if not debug:
        if path.exists(mop_path):
            os.remove(mop_path)
        if path.exists(out_path):
            os.remove(out_path)
        if path.exists(log_path):
            os.remove(log_path)

    xyz_list = np.append(
        np.asarray(Z)[:, np.newaxis].astype(str), np.asarray(Co).astype(str), axis=1
    ).astype(str)

    xyz_str = "\n".join([" ".join(x) for x in xyz_list])

    mop_str = ""
    mop_str += "xyz PM7 PDBOUT\n"
    mop_str += "\n\n"
    mop_str += xyz_str

    # print(mop_str)
    with open(mop_path, "w") as f:
        f.write(mop_str)
    exec_str = "mopac "
    try:
        # os.environ['']
        mopac_str = exec_str + mop_path + " > " + log_path
        process = subprocess.Popen(mopac_str, shell=True)
        process.wait()

    except Exception as ex:
        print("mopac failed with exception: ", ex)
        raise ex

    return
