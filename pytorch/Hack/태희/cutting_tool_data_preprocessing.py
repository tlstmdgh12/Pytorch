from xlrd import open_workbook

import pandas as pd
import os

from functions import *


'''
[variable name]
case
run
tm = tool maker             공구 제조사
em = equipment maker        장비 제조사
tr = tool round             공구직경
tn = tool name              공구명
nm = number of manufactured 생산수량
nu = number of processed    가공수행횟수
vertical =                  세로 치수
cross =                     교차 치수
hr = half round             반경
angle_1 =                   각도 1
angle_2 =                   각도 2
nom = nominal               명의적인
real =                      실제적인
'''
# Keyword to Index
case_idx_dict = {
    "1": 0, "2": 1, "3": 2, "4": 3
}

tm_idx_dict = {
    "WD": 0, "SV": 1, "KL": 2, "YG": 3, "DT": 4
}

em_idx_dict = {
    "D1": 0, "D2": 1, "W1": 2, "W2": 3, "D3": 4, "D4": 5, "W3": 6, "H1": 7, "D5": 8
}

tr_idx_dict = {
    "6": 0, "7.5": 1, "8": 2, "10": 3, "16": 4
}

tn_idx_dict = {
    "REM": 0, "EM": 1, "DR": 2
}

measure_idx_dict = {
    "nom_vertical": 0,
    "real_vertical": 1,
    "nom_cross": 2,
    "real_cross": 3,
    "nom_hr": 4,
    "real_hr": 5,
    "nom_angle1": 6,
    "real_angle1": 7,
    "nom_angle2": 8,
    "real_angle2": 9
}

save_path = r"../../../Hack/Hackathon_2024/prep_data"
if not os.path.exists(save_path):
    os.makedirs(save_path)

outer_path = r"../../../Hack/Hackathon_2024/original_data/01. Cutting_tool_data"
folder_list = os.listdir(outer_path)

case_columns = columnize("case", case_idx_dict.keys())
tm_columns = columnize("tm", tm_idx_dict.keys())
em_columns = columnize("em", em_idx_dict.keys())
tr_columns = columnize("tr", tr_idx_dict.keys())
tn_columns = columnize("tn", tn_idx_dict.keys())

df_columns = case_columns + ["run"] + tm_columns + em_columns + tr_columns + tn_columns + ["nm", "nu"] +\
             list(measure_idx_dict.keys())
df = pd.DataFrame(columns=df_columns)
df.index.name = "index"

for folder_name in folder_list:
    case_idx, run_idx = folder_name.split("_")
    case_idx = str(case_idx[-1])
    run_idx = run_idx[-1]
    inner_path = os.path.join(outer_path, folder_name)
    file_list = os.listdir(inner_path)
    for file_name in file_list:
        if file_name == "picture":
            continue

        # Data from Title
        title = file_name.replace(".xls", "")
        case_onehot, tm_onehot, em_onehot, tr_onehot, tn_onehot = initialize_onehot(
            [case_idx_dict, tm_idx_dict, em_idx_dict, tr_idx_dict, tn_idx_dict]
        )

        tm, em, tool, case, nm, nu = title.split("_")
        tr, tn = split_string_to_float_and_str(tool)


        case_onehot = point_onehot(case_idx_dict[case_idx], case_onehot)
        tm_onehot = point_onehot(tm_idx_dict[tm], tm_onehot)
        em_onehot = point_onehot(em_idx_dict[em], em_onehot)
        tr_onehot = point_onehot(tr_idx_dict[tr], tr_onehot)
        tn_onehot = point_onehot(tn_idx_dict[tn], tn_onehot)

        row = case_onehot + [run_idx] + tm_onehot + em_onehot + tr_onehot + tn_onehot + [nm, nu]

        # Data from Sheet
        data_path = os.path.join(inner_path, file_name)
        data = open_workbook(data_path)
        data_df = data.sheet_by_index(0)
        measure = False
        insheet_data = ["" for _ in range(10)]
        for rx in range(data_df.nrows):
            if data_df.row(rx)[0].value == "측정 값":
                measure = True
                for idx, col in enumerate(data_df.row(rx)):
                    if col.value == "명의적인":
                        nom_idx = idx
                    elif col.value == "실제적인":
                        real_idx = idx
                continue
            elif not measure:
                continue
            elif data_df.row(rx)[0].value == "":
                break
            if data_df.row(rx)[0].value == "세로 치수":
                key = "_vertical"
            elif data_df.row(rx)[0].value == "교차 치수":
                key = "_cross"
            elif data_df.row(rx)[0].value == "반경":
                key = "_hr"
            elif data_df.row(rx)[0].value == "각도 1":
                key = "_angle1"
            elif data_df.row(rx)[0].value == "각도 2":
                key = "_angle2"
            insheet_data[measure_idx_dict["nom" + key]] = data_df.row(rx)[nom_idx].value
            insheet_data[measure_idx_dict["real" + key]] = data_df.row(rx)[real_idx].value
        row += insheet_data

        for idx, value in enumerate(row):
            if value == "":
                continue
            row[idx] = float(value)

        # save in df
        df.loc[len(df), :] = row

save_path = os.path.join(save_path, "cutting_tool_data.csv")
df.to_csv(save_path)
