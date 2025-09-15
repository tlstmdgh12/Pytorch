import numpy as np
import pandas as pd
import os

from functions import *


input_col_from_machining = [
    # "hh:mm:ss:ms",
    "Sampling Interval",
    "Block No",
    "G-code",
    "G80",
    "M-code",
    "Start",
    "mode",
    "x",
    "y",
    "z",
    "a",
    "b",
    "c",
    "spindle load",
    "command RPM",
    "command Feedrate",
    "actual RPM",
    "actual Feedrate",
    "actLoad",
    "Ref_upper",
    "Ref_lower",
    "PLCFOV",
    "cmdFOV",
    "cmdSOV",
    "userASCOn",
    "userAFCon",
    "AdaptiveOn",
    "TWon",
    "C1",
    "C2",
    "C3",
    "C4",
    "A1",
    "A1h",
    "A1 chatter",
    "A2",
    "A2H",
    "A2 chatter"
]

case_2_program_dict = {
    "1": "OI1002",  # case1
    "2": "OI2001",  # case2
    "3": "OI3002",  # case3
    "4": "OI4001",  # case4
}

tr_2_tn_dict = {
    "16": "T8_16REM",
    "10": "T10_10EM",
    "8": "T11_8EM",
    # "7.5": "T9_7.5DR",
    "6": "T12_6EM",
}


machining_data_point = 0.5

prep_data_path = r"../../../Hack/Hackathon_2024/prep_data"
cutting_tool_data_path = os.path.join(prep_data_path, "cutting_tool_data.csv")
save_path = r"../../../Hack/Hackathon_2024/input_data"
if not os.path.exists(save_path):
    os.makedirs(save_path)

cutting_tool_data_df = pd.read_csv(cutting_tool_data_path, index_col="index")

input_data_columns = list(cutting_tool_data_df.columns) + input_col_from_machining

empty_row = [np.nan for _ in range(len(input_col_from_machining))]

input_data_df = pd.DataFrame(columns=input_data_columns)
input_data_df.index.name = "index"
for cutting_tool_data_index in cutting_tool_data_df.index:
    cutting_tool_row = list()
    for cutting_tool_data_col in cutting_tool_data_df.columns:
        value = cutting_tool_data_df.loc[cutting_tool_data_index, cutting_tool_data_col]
        cutting_tool_row.append(value)
        if ("case" in cutting_tool_data_col) and (value == 1.):
            _, case_num = cutting_tool_data_col.split("_")
            program_name = case_2_program_dict[case_num]
        elif cutting_tool_data_col == "run":
            run_num = int(value)
        elif ("tr" in cutting_tool_data_col) and (value == 1.):
            _, tr = cutting_tool_data_col.split("_")
            tn = tr_2_tn_dict[tr]
        elif "nm" in cutting_tool_data_col:
            nm = int(value)
        elif "nu" in cutting_tool_data_col:
            nu = int(value)
    machining_data_path = os.path.join(prep_data_path, r"normalize\case{}_run{}".format(case_num, run_num))
    name_base = "I-CUT400M_{}_{}_{}_{}_{}".format(program_name, tn, case_num, nm, nu)
    if not os.path.exists(machining_data_path):
        row = cutting_tool_row + empty_row
        input_data_df.loc[len(input_data_df), :] = row
        break

    machining_data_existed = False
    for machining_data_name in os.listdir(machining_data_path):
        if name_base in machining_data_name:
            machining_data_existed = True
            machining_data_df = pd.read_csv(os.path.join(machining_data_path, machining_data_name))
            machining_data_index = round(len(machining_data_df) * machining_data_point)
            machining_data_row = list()
            for machining_data_col in input_col_from_machining:
                if machining_data_col != "hh:mm:ss:ms":
                    machining_data_col = " " + machining_data_col
                value = machining_data_df.loc[machining_data_index, machining_data_col]
                machining_data_row.append(value)
            input_data_df.loc[len(input_data_df), :] = cutting_tool_row + machining_data_row

    if not machining_data_existed:
        row = cutting_tool_row + empty_row
        input_data_df.loc[len(input_data_df), :] = row

input_data_df.to_csv(os.path.join(save_path, "input_data.csv"))
