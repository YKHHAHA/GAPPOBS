import os
import copy
import pickle
import numpy as np
import networkx as nx
from pathlib import Path
from scipy import sparse
from pypower.api import makePTDF
from legacy_dc.case_data.case39 import case39
from legacy_dc.case_data.case118 import case118
from legacy_dc.case_data.case300 import case300
from legacy_dc.case_data.caseIT import caseIT
from pypower.idx_bus import BUS_I, BUS_TYPE, PD, QD, VA, VM, PV, PQ, REF
from pypower.idx_brch import F_BUS, T_BUS, RATE_A, PF,BR_STATUS,QT
from pypower.idx_gen import GEN_BUS, PG, QG, GEN_STATUS
from legacy_dc.power_functions.rundcpf_my import rundcpf_my
current_file_path = Path(__file__).resolve()

class FaultChainEnv:
    """
    一个遵循 OpenAI Gym 风格的、经过重构的电网连锁故障环境。
    """
    def __init__(self,
                 select_case="39",
                 loading_factor=1.0,
                 max_steps=3,
                 action_space_mode='all_lines',
                 work_mode='train',
                 num_edge_feature=1,
                 edge_feature='noE'):
        self.select_case = select_case
        self.action_space_mode = action_space_mode
        self.work_mode = work_mode
        self.loading_factor = loading_factor
        self.max_steps = max_steps
        self.current_ppc = None
        self.current_adjacency = None
        self.action_sequence = []
        self.total_load_shed = 0.0
        self.step_load_shed = 0.0
        self.reward_env = 0.0
        self.link_flag_vector = None
        self.num_total_action = 0
        self.initial_ppc = None
        self.total_load = 0
        self.num_edge_feature = num_edge_feature
        self.edge_feature=edge_feature
        self._initialize_ppc()

    def _solve_dc(self, ppc):
        return rundcpf_my(ppc)

    @staticmethod
    def _nominal_state(ppc):
        # No PF is required before the next imposed outage. A whole-network
        # solve here is singular after valid islands have already formed.
        result = copy.deepcopy(ppc)
        branch = np.zeros((len(ppc['branch']), 17), dtype=float)
        branch[:, :13] = ppc['branch'][:, :13]
        result['branch'] = branch
        return result

    def _balance_island(self, ppc, buses, generators):
        raise NotImplementedError("Use the dc-corrected-v1 adapter's bounded balancing rule")

    def _initialize_ppc(self):
        """执行所有一次性的、耗时的预处理工作。"""
        if self.select_case == "39":
            ppc = case39()
            self.capacity_file = f'{current_file_path.parent}/n1_capacity_files/case39_n1_capacities.npy'
        elif self.select_case == "118":
            ppc = case118()
            self.capacity_file = f'{current_file_path.parent}/n1_capacity_files/case118_n1_capacities.npy'
            if self.action_space_mode == 'all_lines':
                self.sortedIndicesHeavyList = list(range(0, 179))
            elif self.action_space_mode == 'GRNN':
                self.sortedIndicesHeavyList = [2, 3, 4, 6, 7, 8, 9, 10, 20, 22, 30, 31, 32, 35, 36, 37, 40, 49, 50, 51,
                                               52, 53, 65, 69, 86, 89, 90, 92, 93, 94, 97, 98, 99, 103, 111, 113, 118,
                                               119, 120, 121, 123, 129, 130, 131, 132, 134, 155, 159, 169, 175]
            else:
                self.sortedIndicesHeavyList = list(range(0, 179))
            self.num_total_action = len(self.sortedIndicesHeavyList)
            self.sortedIndicesHeavyArray = np.array(self.sortedIndicesHeavyList)
            self.lineIndextoNewIndexConverter = {lineIndex: newIndex for newIndex, lineIndex in enumerate(self.sortedIndicesHeavyList)}
            self.newIndexToLineIndexConverter = {newIndex: lineIndex for newIndex, lineIndex in enumerate(self.sortedIndicesHeavyList)}
        elif self.select_case == "300":
            ppc = case300()
            self.capacity_file = f'{current_file_path.parent}/n1_capacity_files/case300_n1_capacities.npy'
            if self.action_space_mode == 'all_lines':
                self.sortedIndicesHeavyList = list(range(0, 409))
            self.num_total_action = len(self.sortedIndicesHeavyList)
            self.sortedIndicesHeavyArray = np.array(self.sortedIndicesHeavyList)
            self.lineIndextoNewIndexConverter = {lineIndex: newIndex for newIndex, lineIndex in enumerate(self.sortedIndicesHeavyList)}
            self.newIndexToLineIndexConverter = {newIndex: lineIndex for newIndex, lineIndex in enumerate(self.sortedIndicesHeavyList)}
        elif self.select_case == "IT":
            ppc = caseIT()
            self.capacity_file = f'{current_file_path.parent}/n1_capacity_files/caseIT_n1_capacities.npy'
            if self.action_space_mode == 'all_lines':
                self.sortedIndicesHeavyList = list(range(0, 641))
            self.num_total_action = len(self.sortedIndicesHeavyList)
            self.sortedIndicesHeavyArray = np.array(self.sortedIndicesHeavyList)
            self.lineIndextoNewIndexConverter = {lineIndex: newIndex for newIndex, lineIndex in enumerate(self.sortedIndicesHeavyList)}
            self.newIndexToLineIndexConverter = {newIndex: lineIndex for newIndex, lineIndex in enumerate(self.sortedIndicesHeavyList)}
        else:
            ppc = case39()
            self.capacity_file = f'{current_file_path.parent}/n1_capacity_files/case39_n1_capacities.npy'
            self.num_total_action = np.size(ppc['branch'],0)

        ppc["branch"] = ppc["branch"][:, 0:13]
        ppc["bus"] = ppc["bus"][:, 0:13]
        ppc["gen"] = ppc["gen"][:, 0:21]

        ppc["bus"][:, PD] *= self.loading_factor
        ppc["bus"][:, QD] *= self.loading_factor
        ppc["gen"][:, PG] *= self.loading_factor
        ppc["gen"][:, QG] *= self.loading_factor
        self.total_load = sum(ppc["bus"][:, PD])
        bus = ppc["bus"]
        nodeSelectIndex = np.zeros((bus.shape[0], 2))
        for index in range(bus.shape[0]):
            nodeSelectIndex[index, 0] = index + 1
            nodeSelectIndex[index, 1] = bus[index, 0]
            bus[index, 0] = index + 1
        bus = bus[bus[:, 0].argsort()]
        ppc["bus"] = bus
        gen = ppc["gen"]
        for index in range(gen.shape[0]):
            gen[index, 0] = nodeSelectIndex[np.argwhere(gen[index, 0] == nodeSelectIndex[:, 1]), 0]
        ppc["gen"] = gen[gen[:, 0].argsort()]

        branch_tmp = ppc["branch"]
        for index in range(branch_tmp.shape[0]):
            branch_tmp[index, 0] = nodeSelectIndex[np.argwhere(branch_tmp[index, 0] == nodeSelectIndex[:, 1]), 0]
            branch_tmp[index, 1] = nodeSelectIndex[np.argwhere(branch_tmp[index, 1] == nodeSelectIndex[:, 1]), 0]
        ppc["branch"] = branch_tmp

        for i in range(ppc["branch"].shape[0]):
            for j in range(i + 1, ppc["branch"].shape[0]):
                if (ppc["branch"][i, 0] == ppc["branch"][j, 0] and ppc["branch"][i, 1] == ppc["branch"][j, 1]) or \
                        (ppc["branch"][i, 0] == ppc["branch"][j, 1] and ppc["branch"][i, 1] == ppc["branch"][j, 0]):
                    ppc["branch"][i, RATE_A] += ppc["branch"][j, RATE_A]
                    ppc["branch"][j, :] = 0
        ppc["branch"] = np.delete(ppc["branch"], np.argwhere(ppc["branch"][:, 0] == 0), axis=0)
        if self.action_space_mode == 'all_lines':
            self.num_total_action = np.size(ppc['branch'], 0)
        powerInj_consume = ppc["bus"][:, PD]
        powerInj_supply = np.zeros_like(powerInj_consume)
        for index in range(ppc["gen"].shape[0]):
            gen_bus_idx = np.argwhere(ppc["bus"][:, BUS_I] == ppc["gen"][index, GEN_BUS])
            if gen_bus_idx.size > 0:
                powerInj_supply[gen_bus_idx] += ppc["gen"][index, PG]
        if np.sum(powerInj_consume) > 1e-6:
            ppc["bus"][:, PD] *= (np.sum(powerInj_supply) / np.sum(powerInj_consume))
        # 分配唯一的运行时索引 (0 to M-1) 到第13列
        index_vector = np.arange(ppc["branch"].shape[0]).reshape(-1, 1)
        ppc["branch"] = np.concatenate([ppc["branch"], index_vector], axis=1)
        # load capacity file
        if os.path.exists(self.capacity_file):
            n1_capacities = np.load(self.capacity_file)
            # 确保加载的容量向量长度与当前支路数量匹配
            if n1_capacities.shape[0] == ppc['branch'].shape[0]:
                ppc['branch'][:, RATE_A] = n1_capacities
            else:
                pass
        else:
            pass
        # 存储初始的、干净的ppc对象和其他静态信息,这里的initial_ppc是可以通过潮流计算的
        self.initial_ppc = copy.deepcopy(ppc)
        self.num_buses = self.initial_ppc['bus'].shape[0]
        # 创建初始的邻接矩阵和容量信息
        self.initial_adjacency, self.initial_capacity_matrix, self.initial_capacity_vector, self.initial_link_set = self._build_matrices(
            self.initial_ppc)
        # --- 3. 计算并存储初始总负荷 ---
        self.total_initial_load = np.sum(self.initial_ppc['bus'][:, PD])
        # 防止初始负荷为0导致除零错误
        if self.total_initial_load < 1e-6:
            self.total_initial_load = 1.0

    def _build_matrices(self, ppc):
        """根据给定的ppc构建邻接矩阵和容量矩阵/向量。"""
        num_buses = ppc['bus'].shape[0]
        adj = np.zeros((num_buses, num_buses))
        capacity_matrix = np.zeros((num_buses, num_buses))
        branch = ppc['branch']
        capacity_vector = branch[:, RATE_A].reshape(-1, 1)
        capacity_vector[capacity_vector == 0] = 9900  # 处理0容量
        link_row = []
        link_col = []
        for i in range(branch.shape[0]):
            f_bus = int(branch[i, F_BUS]) - 1
            t_bus = int(branch[i, T_BUS]) - 1
            adj[f_bus, t_bus] = 1
            adj[t_bus, f_bus] = 1
            capacity_matrix[f_bus, t_bus] = branch[i, RATE_A]
            capacity_matrix[t_bus, f_bus] = branch[i, RATE_A]
            link_row.append(branch[i, F_BUS])
            link_col.append(branch[i, T_BUS])
        link_set = np.c_[link_row, link_col]
        return sparse.csr_matrix(adj), capacity_matrix, capacity_vector, link_set

    def _get_state_representation(self, current_result, current_ppc):
        """从仿真结果中提取并格式化状态信息。"""
        adj = self._get_adjacency_matrix()
        va = current_result['bus'][:, VA]
        vm = current_result['bus'][:, VM]
        load_p = current_ppc['bus'][:, PD]
        load_q = current_ppc['bus'][:, QD]
        gen_p_map, gen_q_map = {}, {}
        for g in current_ppc['gen']:
            if g[GEN_STATUS] > 0:
                b = int(g[GEN_BUS])
                gen_p_map[b] = gen_p_map.get(b, 0.0) + g[PG]
                gen_q_map[b] = gen_q_map.get(b, 0.0) + g[QG]
        gen_p = np.array([gen_p_map.get(bus_id, 0) for bus_id in current_ppc['bus'][:, BUS_I]])
        gen_q = np.array([gen_q_map.get(bus_id, 0) for bus_id in current_ppc['bus'][:, BUS_I]])
        powerFlowVector = current_result["branch"][:, PF] if current_result['branch'].size > 0 else np.array([])
        action_decision = np.c_[current_ppc["branch"][:, 13], current_ppc["branch"][:, RATE_A], powerFlowVector] if \
            current_ppc['branch'].size > 0 else np.array([[]])
        if self.select_case != "39" and self.select_case != "57":
            action_decision = action_decision[np.isin(action_decision[:, 0], self.sortedIndicesHeavyArray)]
        return adj, va, vm, load_p, load_q, gen_p, gen_q, action_decision

    def _get_adjacency_matrix(self):
        """根据当前支路构建邻接矩阵。"""
        adj = np.zeros((self.num_buses, self.num_buses), dtype=np.float32)
        for branch in self.current_ppc['branch']:
            f_bus = int(branch[F_BUS]) - 1
            t_bus = int(branch[T_BUS]) - 1
            adj[f_bus, t_bus] = 1
            adj[t_bus, f_bus] = 1
        return adj

    def reset(self):
        """重置环境到初始状态。"""
        self.current_ppc = copy.deepcopy(self.initial_ppc)
        self.current_adjacency = copy.deepcopy(self.initial_adjacency)
        self.action_sequence = []
        self.total_load_shed = 0.0
        self.step_load_shed = 0.0
        self.reward_env = 0.0
        self.link_flag_vector = np.ones((self.initial_ppc['branch'].shape[0], 1))
        initial_result, success = self._solve_dc(self.current_ppc)
        self.current_ppc["bus"] = initial_result["bus"].copy()
        self.current_ppc["gen"] = initial_result["gen"].copy()
        if self.work_mode == 'train' or self.work_mode == 'evaluate':
            if self.edge_feature == 'EB':
                # EB
                initial_eb_values = self.get_eb_func(100, self.current_ppc)
            elif self.edge_feature == 'P':
                # powerFlow
                initial_eb_values = abs(initial_result['branch'][:, 13])
            elif self.edge_feature == 'x':
                # x
                initial_eb_values = self.current_ppc['branch'][:, 3]
            elif self.edge_feature == 'PEB':
                # PEB
                initial_eb_values1 = abs(initial_result['branch'][:, 13])
                initial_eb_values2 = self.get_eb_func(100, self.current_ppc)
                initial_eb_values = np.stack((initial_eb_values1, initial_eb_values2), axis=1)
            elif self.edge_feature == 'Px':
                # Px
                initial_eb_values1 = abs(initial_result['branch'][:, 13])
                initial_eb_values2 = self.current_ppc['branch'][:, 3]
                initial_eb_values = np.stack((initial_eb_values1, initial_eb_values2), axis=1)
            elif self.edge_feature == 'PxRE':
                # PxRE
                initial_eb_values1 = abs(initial_result['branch'][:, 13])
                initial_eb_values2 = self.current_ppc['branch'][:, 3]
                initial_eb_values3 = np.random.rand(*initial_eb_values2.shape)
                initial_eb_values = np.stack((initial_eb_values1, initial_eb_values2,initial_eb_values3), axis=1)
            elif self.edge_feature == 'PxEB':
                # PxEB
                initial_eb_values1 = abs(initial_result['branch'][:, 13])
                initial_eb_values2 = self.current_ppc['branch'][:, 3]
                initial_eb_values3 = self.get_eb_func(100, self.current_ppc)
                initial_eb_values = np.stack((initial_eb_values1, initial_eb_values2,initial_eb_values3), axis=1)
            elif self.edge_feature == 'xEB':
                # xEB
                initial_eb_values1 = self.current_ppc['branch'][:, 3]
                initial_eb_values2 = self.get_eb_func(100, self.current_ppc)
                initial_eb_values = np.stack((initial_eb_values1, initial_eb_values2), axis=1)
            elif self.edge_feature == 'RE':
                # randomE
                initial_eb_values_ = self.current_ppc['branch'][:, 3]
                initial_eb_values = np.random.rand(*initial_eb_values_.shape)
            elif self.edge_feature == 'noE':
                # noE
                initial_eb_values_ = self.current_ppc['branch'][:, 3]
                initial_eb_values = np.zeros(*initial_eb_values_.shape)
            elif self.edge_feature == 'PEBRE':
                # PEBRE
                initial_eb_values1 = abs(initial_result['branch'][:, 13])
                initial_eb_values2 = self.get_eb_func(100, self.current_ppc)
                initial_eb_values3 = np.random.rand(*initial_eb_values1.shape)
                initial_eb_values = np.stack((initial_eb_values1, initial_eb_values2,initial_eb_values3), axis=1)
            elif self.edge_feature == 'PxEBRE':
                # PxEBRE
                initial_eb_values1 = abs(initial_result['branch'][:, 13])
                initial_eb_values2 = self.current_ppc['branch'][:, 3]
                initial_eb_values3 = self.get_eb_func(100, self.current_ppc)
                initial_eb_values4 = np.random.rand(*initial_eb_values1.shape)
                initial_eb_values = np.stack((initial_eb_values1, initial_eb_values2,initial_eb_values3,initial_eb_values4), axis=1)
            elif self.edge_feature == 'xEBRE':
                # xEBRE
                initial_eb_values1 = self.current_ppc['branch'][:, 3]
                initial_eb_values2 = self.get_eb_func(100, self.current_ppc)
                initial_eb_values3 = np.random.rand(*initial_eb_values1.shape)
                initial_eb_values = np.stack((initial_eb_values1, initial_eb_values2,initial_eb_values3), axis=1)
            elif self.edge_feature == 'xRE':
                # xRE
                initial_eb_values1 = self.current_ppc['branch'][:, 3]
                initial_eb_values2 = np.random.rand(*initial_eb_values1.shape)
                initial_eb_values = np.stack((initial_eb_values1, initial_eb_values2), axis=1)
            elif self.edge_feature == 'EBRE':
                # EBRE
                initial_eb_values1 = self.get_eb_func(100, self.current_ppc)
                initial_eb_values2 = np.random.rand(*initial_eb_values1.shape)
                initial_eb_values = np.stack((initial_eb_values1, initial_eb_values2), axis=1)
            elif self.edge_feature == 'PRE':
                # PRE
                initial_eb_values1 = abs(initial_result['branch'][:, 13])
                initial_eb_values2 = np.random.rand(*initial_eb_values1.shape)
                initial_eb_values = np.stack((initial_eb_values1, initial_eb_values2), axis=1)
            else:
                print('Error: No such edge feature.')
            initial_eb_map = {}
            if self.current_ppc['branch'].size > 0 and len(initial_eb_values) == self.current_ppc['branch'].shape[0]:
                # self.current_ppc['branch']的第13列是原始线路索引
                for i, branch_row in enumerate(self.current_ppc['branch']):
                    original_line_idx = int(branch_row[13])
                    initial_eb_map[original_line_idx] = initial_eb_values[i]
            else:
                print("Warning in Env_new.reset: Mismatch or empty branches, initial EB map might be incomplete.")
        # 附加运行时索引到结果中，以便bDC_calculation使用
        temp = self.current_ppc["branch"][:, 13].reshape(-1, 1)
        initial_result["branch"] = np.concatenate([initial_result["branch"], temp], axis=1)
        adj, va, vm, load_p, load_q, gen_p, gen_q, ad = self._get_state_representation(initial_result, self.current_ppc)

        if self.work_mode == 'train' or self.work_mode == 'evaluate':
            return (adj, va, vm, load_p, load_q, gen_p, gen_q, initial_eb_map, 0.0, False, 0.0, ad, self.initial_ppc['branch'],
                    self.initial_ppc['bus'])
        else:
            return (adj, va, vm, load_p, load_q, gen_p, gen_q, 0.0, False, 0.0, ad, self.initial_ppc['branch'],
                    self.initial_ppc['bus'])

    def step(self, physical_action):
        """执行一个动作 (断开一条物理线路)。"""
        self.action_sequence.append(physical_action)
        tmp_index = np.array([physical_action])
        initFail = self.initial_link_set[tmp_index, :]
        voltageAngles = np.zeros(self.num_buses, dtype=float)  # 占位符
        alpha = 1.0

        if self.work_mode == 'train' or self.work_mode == 'evaluate':
            (powerFlowVector, eb_vector_final, ppc_after_step, adj_after_step,
             S, gen_shed, step_load_shed, self.link_flag_vector) = self.DC_calculation(
                voltageAngles,
                copy.deepcopy(self.current_ppc),
                copy.deepcopy(self.current_adjacency),
                self.initial_capacity_matrix,
                self.initial_capacity_vector,
                alpha,
                initFail,
                tmp_index,
                copy.deepcopy(self.link_flag_vector)
            )
            next_eb_map = {}
            if ppc_after_step['branch'].size > 0 and len(eb_vector_final) == ppc_after_step['branch'].shape[0]:
                for i, branch_row in enumerate(ppc_after_step['branch']):
                    original_line_idx = int(branch_row[13])
                    next_eb_map[original_line_idx] = eb_vector_final[i]
            else:
                pass
        else:
            (powerFlowVector, ppc_after_step, adj_after_step,
             S, gen_shed, step_load_shed, self.link_flag_vector) = self.DC_calculation(
                voltageAngles,
                copy.deepcopy(self.current_ppc),
                copy.deepcopy(self.current_adjacency),
                self.initial_capacity_matrix,
                self.initial_capacity_vector,
                alpha,
                initFail,
                tmp_index,
                copy.deepcopy(self.link_flag_vector)
            )
        self.current_ppc = ppc_after_step
        self.current_adjacency = adj_after_step
        self.total_load_shed += step_load_shed
        self.step_load_shed = step_load_shed
        result_after_step = copy.deepcopy(self.current_ppc)
        result_after_step['bus'][:, VA] = voltageAngles
        result_after_step['bus'][:, VM] = 1.0
        if result_after_step['branch'].size > 0:
            num_branches_after_step = result_after_step['branch'].shape[0]
            branch_result_matrix = np.zeros((num_branches_after_step, 17))
            if result_after_step['branch'].shape[1] >= 14:
                branch_result_matrix[:, :14] = result_after_step['branch'][:, :14]
            branch_result_matrix[:, PF] = powerFlowVector
            result_after_step['branch'] = branch_result_matrix
        (next_adj, next_va, next_vm, next_load_p, next_load_q, next_gen_p, next_gen_q, next_ad) = self._get_state_representation(result_after_step, self.current_ppc)

        done = len(self.action_sequence) >= self.max_steps
        self.reward_env = self.step_load_shed
        '''
        if done:
            self.reward_env = self.total_load_shed
        else:
            self.reward_env = 0
        '''
        if self.work_mode == 'train' or self.work_mode == 'evaluate':
            return (next_adj, next_va, next_vm, next_load_p, next_load_q, next_gen_p, next_gen_q,
                    next_eb_map, self.step_load_shed, done, self.total_load_shed, next_ad,
                    self.current_ppc['branch'], self.current_ppc['bus'],self.reward_env)
        else:
            return (next_adj, next_va, next_vm, next_load_p, next_load_q, next_gen_p, next_gen_q,
                    self.step_load_shed, done, self.total_load_shed, next_ad,
                    self.current_ppc['branch'], self.current_ppc['bus'],self.reward_env)

    def get_eb_func(self, baseMVA, mpc_input):
        mpc = copy.deepcopy(mpc_input)
        bus_data_orig_ids = mpc['bus'][:, 0].astype(int)
        map_orig_id_to_local_0idx = {orig_id: i for i, orig_id in enumerate(bus_data_orig_ids)}
        bus = mpc['bus']
        for i in range(bus.shape[0]):
            bus[i, 0] = map_orig_id_to_local_0idx[bus[i, 0]]
        branch = mpc['branch']
        gen = mpc['gen']
        valid_branches_mask = np.ones(branch.shape[0], dtype=bool)
        for i in range(branch.shape[0]):
            from_bus_orig_id = int(branch[i, 0])
            to_bus_orig_id = int(branch[i, 1])
            if from_bus_orig_id in map_orig_id_to_local_0idx and \
                    to_bus_orig_id in map_orig_id_to_local_0idx:
                branch[i, 0] = map_orig_id_to_local_0idx[from_bus_orig_id]
                branch[i, 1] = map_orig_id_to_local_0idx[to_bus_orig_id]
            else:
                valid_branches_mask[i] = False
        branch = branch[valid_branches_mask]
        mpc['branch'] = branch
        if gen.shape[0] > 0:
            valid_gens_mask = np.ones(gen.shape[0], dtype=bool)
            for i in range(gen.shape[0]):
                gen_bus_orig_id = int(gen[i, 0])
                if gen_bus_orig_id in map_orig_id_to_local_0idx:
                    gen[i, 0] = map_orig_id_to_local_0idx[gen_bus_orig_id]
                else:
                    valid_gens_mask[i] = False
            gen = gen[valid_gens_mask]
            mpc['gen'] = gen
        if branch.shape[0] == 0:
            return np.array([])
        line_capacities = branch[:, 5]
        genBus_local = np.unique(gen[:, 0].astype(int)) if gen.shape[0] > 0 else np.array([])
        loadBus_local = np.where(bus[:, 2] > 0)[0]
        refBus_candidates_local = np.where(bus[:, 1] == 3)[0]
        nb = bus.shape[0]
        if nb == 0:
            return np.array([])
        if len(refBus_candidates_local) == 0:
            refBus_local = 0
            if nb > 0 and bus[refBus_local, 1] != 3:
                pv_buses = np.where(bus[:, 1] == 2)[0]
                if len(pv_buses) > 0:
                    refBus_local = pv_buses[0]
        else:
            refBus_local = refBus_candidates_local[0]
        if refBus_local >= nb:
            refBus_local = 0
            if nb == 0:
                return np.array([])
        PTDF = makePTDF(baseMVA, bus, branch, refBus_local)
        nl = branch.shape[0]
        GD_pairs = []
        for g_local in genBus_local:
            for d_local in loadBus_local:
                GD_pairs.append([int(g_local), int(d_local)])
        if not GD_pairs:
            return np.zeros(nl)
        GD_pairs = np.array(GD_pairs)
        numGD = GD_pairs.shape[0]
        # Create a single sparse matrix E of all injection vectors
        g_indices = GD_pairs[:, 0]
        d_indices = GD_pairs[:, 1]
        # Create the E matrix (nb x numGD) directly
        E = np.zeros((nb, numGD))
        E[g_indices, np.arange(numGD)] = 1
        E[d_indices, np.arange(numGD)] = -1
        # Calculate all f_gd vectors in a single matrix multiplication
        f_gd_matrix = PTDF @ E

        adj_matrix = np.zeros((nb, nb))
        for l_idx in range(nl):
            i_local, j_local = branch[l_idx, :2].astype(int)
            adj_matrix[i_local, j_local] = 1
            adj_matrix[j_local, i_local] = 1

        M_gd = np.zeros(numGD)
        graph_nx = nx.Graph(adj_matrix)

        for k in range(numGD):
            g_local, d_local = GD_pairs[k]
            if not graph_nx.has_node(d_local) or not graph_nx.has_node(g_local) or not nx.has_path(graph_nx,source=d_local,target=g_local):
                M_gd[k] = 0
            else:
                flows = f_gd_matrix[:, k]
                nonZeroIdx = np.where(np.abs(flows) > 1e-9)[0]
                if nonZeroIdx.size == 0:
                    M_gd[k] = 0
                else:
                    relevant_capacities = line_capacities[nonZeroIdx]
                    relevant_flows = np.abs(flows[nonZeroIdx])
                    ratioVec = np.full_like(relevant_flows, 1e12)
                    safe_flow_mask = relevant_flows > 1e-9
                    safe_cap_mask = relevant_capacities > 1e-9
                    final_safe_mask = safe_flow_mask & safe_cap_mask
                    if np.any(final_safe_mask):
                        # Apply mask to both numerator and denominator before division
                        ratioVec[final_safe_mask] = relevant_capacities[final_safe_mask] / relevant_flows[final_safe_mask]
                    min_ratio = np.min(ratioVec)
                    M_gd[k] = min_ratio if min_ratio < 1e12 else 0

        # Create masks for positive and negative flows
        pos_flow_mask = f_gd_matrix > 1e-9
        neg_flow_mask = f_gd_matrix < -1e-9

        # Apply M_gd scaling
        scaled_f_gd = f_gd_matrix * M_gd

        # Calculate sums using masked arrays and sum along the GD_pair axis (axis=1)
        T_p = np.sum(scaled_f_gd * pos_flow_mask, axis=1)
        T_n = np.sum(scaled_f_gd * neg_flow_mask, axis=1)

        T_line = np.maximum(T_p, np.abs(T_n))
        return T_line

    def ensure_slack_bus(self, current_ppc):
        """
        检查并确保给定的ppc数据中有一个有效的参考母线。
        会直接修改 current_ppc['bus'] 中的 BUS_TYPE。
        返回 True 如果成功设置或已存在slack，False 如果无法设置或孤岛太小。
        假设 current_ppc['bus'][:, BUS_I] 是1-based的母线号。
        """
        buses = current_ppc['bus']
        gens = current_ppc['gen']
        num_buses_in_current_ppc = buses.shape[0]
        if num_buses_in_current_ppc == 0:
            return False  # 空岛，无法设置
        if num_buses_in_current_ppc == 1:
            # 单母线孤岛，DC潮流意义不大，但可以将其类型设为REF以避免某些错误
            # 但仍可能因B矩阵无法形成而失败，取决于rundcpf_my的鲁棒性
            # 通常这种情况应该直接处理为负荷全失
            buses[0, BUS_TYPE] = REF
            return True  # 标记为已尝试设置
        # 1. 检查是否已存在 REF 母线 (BUS_TYPE == 3)
        ref_bus_indices_local = np.where(buses[:, BUS_TYPE] == REF)[0]
        if len(ref_bus_indices_local) > 0:
            return True  # 已存在参考母线
        # 2. 如果没有 REF 母线, 尝试设置一个新的
        new_ref_bus_local_idx = -1
        # 2a. 优先选择 PV 母线 (BUS_TYPE == 2)
        pv_bus_indices_local = np.where(buses[:, BUS_TYPE] == PV)[0]
        if len(pv_bus_indices_local) > 0:
            # 选择第一个PV母线，或者可以根据其他标准 (如连接的发电机容量最大)
            new_ref_bus_local_idx = pv_bus_indices_local[0]
        # 2b. 如果没有PV母线，选择连接了活动发电机的母线
        if new_ref_bus_local_idx == -1 and gens.shape[0] > 0:
            active_gens = gens[gens[:, GEN_STATUS] > 0]  # 只考虑在运发电机
            if active_gens.shape[0] > 0:
                # 获取这些发电机连接的母线的原始编号 (1-based)
                gen_bus_numbers_orig = active_gens[:, GEN_BUS].astype(int)
                # 找到这些原始编号在当前孤岛母线列表中的局部索引
                for gb_orig in gen_bus_numbers_orig:
                    match_indices = np.where(buses[:, BUS_I] == gb_orig)[0]
                    if len(match_indices) > 0:
                        # 检查该母线是否已经是PQ类型，如果是，可以考虑提升
                        if buses[match_indices[0], BUS_TYPE] == PQ:
                            new_ref_bus_local_idx = match_indices[0]
                            break
                        elif new_ref_bus_local_idx == -1:  # 如果还没选上，先选这个
                            new_ref_bus_local_idx = match_indices[0]
        # 2c. 如果还是没有，使用负荷最小的母线 (原策略)
        if new_ref_bus_local_idx == -1:
            # 确保至少有一个母线才执行
            if num_buses_in_current_ppc > 0:
                min_load_val = np.min(buses[:, PD])
                potential_ref_buses_local = np.where(buses[:, PD] == min_load_val)[0]
                if len(potential_ref_buses_local) > 0:
                    new_ref_bus_local_idx = potential_ref_buses_local[0]
                else:
                    new_ref_bus_local_idx = 0
            else:
                return False
        if new_ref_bus_local_idx != -1:
            buses[new_ref_bus_local_idx, BUS_TYPE] = REF
            return True
        return False

    def _calculate_and_update_edge_map(self, current_ppc_for_edge_calc, target_edge_map, result):
        if current_ppc_for_edge_calc["branch"].shape[0] == 0 or current_ppc_for_edge_calc["branch"].shape[1] <= 13:  # 检查原始索引列
            return
        if self.edge_feature == 'EB':
            # EB
            edge_feature = self.get_eb_func(100, current_ppc_for_edge_calc)
        elif self.edge_feature == 'P':
            # powerFlow
            edge_feature = abs(result['branch'][:, 13])
        elif self.edge_feature == 'x':
            # x
            edge_feature = current_ppc_for_edge_calc['branch'][:, 3]
        elif self.edge_feature == 'PEB':
            # PEB
            edge_feature1 = abs(result['branch'][:, 13])
            edge_feature2 = self.get_eb_func(100, current_ppc_for_edge_calc)
            edge_feature = np.stack((edge_feature1, edge_feature2), axis=1)
        elif self.edge_feature == 'PxRE':
            # PxRE
            edge_feature1 = abs(result['branch'][:, 13])
            edge_feature2 = current_ppc_for_edge_calc['branch'][:, 3]
            edge_feature3 = np.random.rand(*edge_feature2.shape)
            edge_feature = np.stack((edge_feature1, edge_feature2, edge_feature3), axis=1)
        elif self.edge_feature == 'Px':
            # Px
            edge_feature1 = abs(result['branch'][:, 13])
            edge_feature2 = current_ppc_for_edge_calc['branch'][:, 3]
            edge_feature = np.stack((edge_feature1, edge_feature2), axis=1)
        elif self.edge_feature == 'PxEB':
            # PxEB
            edge_feature1 = abs(result['branch'][:, 13])
            edge_feature2 = current_ppc_for_edge_calc['branch'][:, 3]
            edge_feature3 = self.get_eb_func(100, current_ppc_for_edge_calc)
            edge_feature = np.stack((edge_feature1, edge_feature2, edge_feature3), axis=1)
        elif self.edge_feature == 'xEB':
            # xEB
            edge_feature1 = current_ppc_for_edge_calc['branch'][:, 3]
            edge_feature2 = self.get_eb_func(100, current_ppc_for_edge_calc)
            edge_feature = np.stack((edge_feature1, edge_feature2), axis=1)
        elif self.edge_feature == 'RE':
            # randomE
            edge_feature_ = current_ppc_for_edge_calc['branch'][:, 3]
            edge_feature = np.random.rand(*edge_feature_.shape)
        elif self.edge_feature == 'noE':
            # noE
            edge_feature_ = current_ppc_for_edge_calc['branch'][:, 3]
            edge_feature = np.zeros(*edge_feature_.shape)
        elif self.edge_feature == 'PEBRE':
            # PEBRE
            edge_feature1 = abs(result['branch'][:, 13])
            edge_feature2 = self.get_eb_func(100, current_ppc_for_edge_calc)
            edge_feature3 = np.random.rand(*edge_feature1.shape)
            edge_feature = np.stack((edge_feature1, edge_feature2,edge_feature3), axis=1)
        elif self.edge_feature == 'PxEBRE':
            # PxEBRE
            edge_feature1 = abs(result['branch'][:, 13])
            edge_feature2 = current_ppc_for_edge_calc['branch'][:, 3]
            edge_feature3 = self.get_eb_func(100, current_ppc_for_edge_calc)
            edge_feature4 = np.random.rand(*edge_feature1.shape)
            edge_feature = np.stack((edge_feature1, edge_feature2,edge_feature3,edge_feature4), axis=1)
        elif self.edge_feature == 'xEBRE':
            # xEBRE
            edge_feature1 = current_ppc_for_edge_calc['branch'][:, 3]
            edge_feature2 = self.get_eb_func(100, current_ppc_for_edge_calc)
            edge_feature3 = np.random.rand(*edge_feature1.shape)
            edge_feature = np.stack((edge_feature1, edge_feature2,edge_feature3), axis=1)
        elif self.edge_feature == 'xRE':
            # xRE
            edge_feature1 = current_ppc_for_edge_calc['branch'][:, 3]
            edge_feature2 = np.random.rand(*edge_feature1.shape)
            edge_feature = np.stack((edge_feature1, edge_feature2), axis=1)
        elif self.edge_feature == 'EBRE':
            # EBRE
            edge_feature1 = self.get_eb_func(100, current_ppc_for_edge_calc)
            edge_feature2 = np.random.rand(*edge_feature1.shape)
            edge_feature = np.stack((edge_feature1, edge_feature2), axis=1)
        elif self.edge_feature == 'PRE':
            # PRE
            edge_feature1 = abs(result['branch'][:, 13])
            edge_feature2 = np.random.rand(*edge_feature1.shape)
            edge_feature = np.stack((edge_feature1, edge_feature2), axis=1)
        else:
            print('Error in _calculate_and_update_edge_map: No such edge feature.')

        if edge_feature is None or len(edge_feature) != \
                current_ppc_for_edge_calc["branch"].shape[0]:
            print(f"警告: get_eb_func 返回的eb值数量与支路数量不匹配。跳过此轮eb更新。")
            print(f"Expected {current_ppc_for_edge_calc['branch'].shape[0]}, Got {len(edge_feature) if edge_feature is not None else 'None'}")
            return
        for i in range(current_ppc_for_edge_calc["branch"].shape[0]):
            original_line_idx = int(current_ppc_for_edge_calc["branch"][i, 13])  # 从ppc结构的第13列取原始索引
            target_edge_map[original_line_idx] = edge_feature[i]

    def graph_construct(self, ppc, link_row, link_column):
        graph = {node: [] for node in range(1, int(ppc["bus"].shape[0]) + 1)}
        for a, b in zip(list(link_row), list(link_column)):
            a = a.item()
            b = b.item()
            graph[a].append(b)
            graph[b].append(a)
        return graph

    def explore(self, graph, current, visited, count, C):
        if current in visited:
            return False
        visited.add(current)
        C[current - 1] = count + 1
        for neighbor in graph[current]:
            self.explore(graph, neighbor, visited, count, C)
        return True

    def conncomp(self, ppc, link_row, link_column):
        """
        A function that runs a DFS on a graph constructed from branches end indices.
        link_row : From indices
        link_column : To indices
        """
        graph = self.graph_construct(ppc, link_row, link_column)
        C = np.zeros((int(ppc["bus"].shape[0]), 1))
        visited = set()
        count = 0

        for node in graph:
            if self.explore(graph, node, visited, count, C) == True:
                count += 1
        return count, C

    def DC_calculation(self, voltageAngles, ppc, adjacency, capacity, capacity_vector, alpha, initFail, tmp_index, link_flag_vector=None):
        """
        voltageAngles (numpy array)    : (modify, Nx1) array should be filled-up with measurements at each bus
        ppc (dict)                     : (modify)      testcase prior to starting the removal process
        adjacency (sparse matrix)      : (modify, NxN)
        capacity (numpy array)         : (NxN) maximum capacity of each branch as a 2-d array
        capacity_vector (numpy array)  : (Lx1) maximum capacity of each branch as 1-d array
        alpha (int)                    : 1
        initFail ()                    : this specifies the buses between which the failure takes place
        tmp_index ()                   : these are line indices that are to be removed 0 -- (L-1) not 1 -- L !! determined by the "actionSpace" vector
        link_flag_vector (numpy array) : (modify, Lx1) To keep track of all the line outages that occur during the course of the simualtion run
        """
        if sparse.issparse(adjacency):
            adjacency = adjacency.toarray()
        if link_flag_vector is None:
            if ppc["branch"].shape[0] > 0:
                link_flag_vector = np.ones((int(ppc["branch"].shape[0]), 1))
            else:  # 如果ppc一开始就没有支路
                link_flag_vector = np.array([])
        # 用于存储最新计算的eb值，键是原始线路索引，值是eb
        if self.work_mode == 'train' or self.work_mode == 'evaluate':
            eb_map_original_idx_to_value = {}
        # --> nominal system ka power flow and construction of a (N x N) matrix "tempur" storing abs value of PFs of all branches.
        # 原始内容开始，初始潮流计算,这里不做slack bus check
        result = self._nominal_state(ppc)
        # 这里的temp是一个永久有效的边的唯一idx索引，在第13列
        temp = ppc["branch"][:, 13]  # powerFlowVector
        temp = np.expand_dims(temp, axis=1)
        # 这里把temp，永久idx索引放到一个结果阵列的最后，第17列
        result["branch"] = np.concatenate([result["branch"], temp], axis=1)

        start_gen = np.sum(result["gen"][:, 1])  # how much generation in the system to start with!
        start_load = np.maximum(result["bus"][:, PD], 0).sum()  # how much load in the system to start with!

        tempur_vector = abs(result["branch"][:, 13])  # (L, )   absoluteVersionofPowerFlowVector   (original ppc)
        tempur = np.zeros((result["bus"].shape[0], result["bus"].shape[0]))  # (N x N) matrix of the absolute power-flows (original ppc)

        for index in range(tempur_vector.shape[0]):
            tempur[int(result["branch"][index, 0]) - 1, int(result["branch"][index, 1]) - 1] = tempur_vector[index]  # (original ppc)
            tempur[int(result["branch"][index, 1]) - 1, int(result["branch"][index, 0]) - 1] = tempur_vector[index]  # (original ppc)

        # --> makes changes in the "adjacency" matrix to reflect outages in init_fail()
        for index in range(initFail.shape[0]):
            adjacency[int(initFail[index, 0]) - 1, int(initFail[index, 1]) - 1] = 0
            adjacency[int(initFail[index, 1]) - 1, int(initFail[index, 0]) - 1] = 0

        link_flag_vector[tmp_index, 0] = 0
        rows_to_delete_mask = np.isin(ppc['branch'][:, 13], tmp_index)
        ppc['branch'] = ppc['branch'][~rows_to_delete_mask]
        # --> solve power flow for the "new ppc" which is a consequence of deleting the the rows!
        link_row = ppc["branch"][:, 0]  # branch FROM
        link_row = np.expand_dims(link_row, axis=1)

        link_column = ppc["branch"][:, 1]  # branch TO
        link_column = np.expand_dims(link_column, axis=1)
        # BFS traversal for connected components!
        link_row = link_row.astype(int)
        link_column = link_column.astype(int)
        S, C = self.conncomp(ppc, link_row, link_column)
        # Load Shedding
        if S > 1:
            result_tmp = copy.deepcopy(result)
            result_tmp["bus"] = np.array([])
            result_tmp["gen"] = np.array([])
            result_tmp["branch"] = np.array([])

            all_islands_solvable = True  # 标记所有孤岛是否都能成功计算潮流
            for index in range(1, S + 1):
                CC_Index = np.argwhere(C == index)  # (-, 2) 2-D indices of numpy array satisfying given condition
                CC_Load = ppc["bus"][CC_Index[:, 0], 2]  # (-,  )
                CC_Gen = np.array([])
                CC_Gen_Index = np.array([])  # (-,  )

                # finding generators and generators indices in this island!
                for j in range(ppc["gen"][:, 0].shape[0]):
                    if ppc["gen"][j, GEN_BUS] in ppc["bus"][CC_Index[:, 0], BUS_I] and ppc["gen"][j, GEN_STATUS] > 0:
                        CC_Gen = np.append(CC_Gen, ppc["gen"][j, 1])
                        CC_Gen_Index = np.append(CC_Gen_Index, j)

                CC_Gen_Index = CC_Gen_Index.astype(int)
                # 关键点：在对 ppc_island 进行潮流计算之前，确保它有平衡节点
                ppc_island = copy.deepcopy(ppc)
                island_can_be_solved = self.ensure_slack_bus(ppc_island)
                # controlled load-generation balance in each island!
                if island_can_be_solved:
                    self._balance_island(ppc, CC_Index[:, 0], CC_Gen_Index)
                    ppc_island["bus"] = ppc["bus"][CC_Index[:, 0], :]
                    ppc_island["gen"] = ppc["gen"][CC_Gen_Index, :]
                    ppc_island["gencost"] = ppc["gencost"][CC_Gen_Index, :]
                    # assigning slack bus to the island if original not present to successfully solve power-flow!
                    if np.argwhere(ppc_island["bus"][:, 1] == 3).shape[0] == 0 and ppc_island["bus"][:, 1].shape[0] > 1:
                        island_slack_set = np.argwhere(ppc_island["bus"][:, 2] == min(ppc_island["bus"][:, 2]))
                        island_slack = island_slack_set[0].item()
                        ppc_island["bus"][island_slack, 1] = 3
                    CC_Branch_Index = np.array([])
                    for t in range(ppc["branch"].shape[0]):
                        if np.argwhere(ppc_island["bus"][:, 0] == ppc["branch"][t, 0]).shape[0] > 0 and \
                                np.argwhere(ppc_island["bus"][:, 0] == ppc["branch"][t, 1]).shape[0] > 0:
                            CC_Branch_Index = np.append(CC_Branch_Index, t)
                    CC_Branch_Index = CC_Branch_Index.astype(int)
                    ppc_island["branch"] = ppc["branch"][CC_Branch_Index, :]
                    if ppc_island["bus"].shape[0] != 0 and ppc_island["gen"].shape[0] != 0:
                        result_island, success_flag = self._solve_dc(ppc_island)
                        if success_flag:
                            voltageAngles[CC_Index[:, 0]] = result_island["bus"][:, 8]
                            temp = ppc_island["branch"][:, 13]
                            temp = np.expand_dims(temp, axis=1)
                            result_island["branch"] = np.concatenate([result_island["branch"], temp], axis=1)
                            if self.work_mode == 'train' or self.work_mode == 'evaluate':
                                self._calculate_and_update_edge_map(ppc_island, eb_map_original_idx_to_value,result_island)

                            result_tmp["bus"] = np.vstack([result_tmp["bus"], result_island["bus"]]) if result_tmp[
                                "bus"].size else result_island["bus"]
                            result_tmp["gen"] = np.vstack([result_tmp["gen"], result_island["gen"]]) if result_tmp[
                                "gen"].size else result_island["gen"]
                            result_tmp["branch"] = np.vstack([result_tmp["branch"], result_island["branch"]]) if \
                                result_tmp["branch"].size else result_island["branch"]
                        else:
                            all_islands_solvable = False
                            voltageAngles[CC_Index[:, 0]] = 0.0
                            # 1. 处理母线数据 (基于 ppc_island)
                            bus_data_for_failed_island = np.copy(ppc_island['bus'])
                            bus_data_for_failed_island[:, VA] = 0.0  # 设置默认相角
                            # 假设所有负荷丢失 (或者根据你的策略调整PD, QD)
                            bus_data_for_failed_island[:, PD] = 0.0
                            bus_data_for_failed_island[:, QD] = 0.0
                            # 2. 处理发电机数据 (基于 ppc_island)
                            gen_data_for_failed_island = np.copy(ppc_island['gen'])
                            if gen_data_for_failed_island.size > 0:  # 检查是否有发电机
                                gen_data_for_failed_island[:, PG] = 0.0  # 设置有功出力为0
                                gen_data_for_failed_island[:, QG] = 0.0  # 设置无功出力为0
                            # 3. 处理支路数据 (基于 ppc_island) 并设置eb=0
                            branch_data_for_failed_island_final_struct = np.array([])  # 初始化
                            if ppc_island['branch'].shape[0] > 0:
                                num_cols_ref = 0
                                if result_tmp["branch"].size > 0:
                                    num_cols_ref = result_tmp["branch"].shape[1]
                                elif 'result' in locals() and result["branch"].size > 0 and \
                                        result["branch"].shape[1] > 17:  # 从主result获取
                                    num_cols_ref = result["branch"].shape[1]
                                else:
                                    num_cols_ref = QT + 1 + 1  # 标准列数 + 1 (为我们附加的原始索引)
                                branch_data_for_failed_island_placeholder = np.zeros((ppc_island['branch'].shape[0], num_cols_ref))
                                branch_data_for_failed_island_placeholder[:, F_BUS] = ppc_island['branch'][:, F_BUS]
                                branch_data_for_failed_island_placeholder[:, T_BUS] = ppc_island['branch'][:, T_BUS]
                                branch_data_for_failed_island_placeholder[:, BR_STATUS] = ppc_island['branch'][:, BR_STATUS]

                                if ppc_island['branch'].shape[1] >= 6:  # 确保有这些列
                                    branch_data_for_failed_island_placeholder[:, 2:6] = ppc_island['branch'][:, 2:6]
                                # 关键：将原始线路索引放在最后一列
                                branch_data_for_failed_island_placeholder[:, -1] = ppc_island['branch'][:, 13]  # 原始索引
                                branch_data_for_failed_island_final_struct = branch_data_for_failed_island_placeholder
                                # 设置该失败孤岛所有支路的 eb 值为 0
                                if self.work_mode == 'train' or self.work_mode == 'evaluate':
                                    for i in range(ppc_island['branch'].shape[0]):
                                        original_line_idx = int(ppc_island['branch'][i, 13])  # 第13列是原始线路索引
                                        eb_map_original_idx_to_value[original_line_idx] = 0.0
                            # 4. 合并到 result_tmp
                            if bus_data_for_failed_island.size > 0:
                                result_tmp["bus"] = np.vstack(
                                    [result_tmp["bus"], bus_data_for_failed_island]) if result_tmp[
                                    "bus"].size else bus_data_for_failed_island
                            if gen_data_for_failed_island.size > 0:
                                result_tmp["gen"] = np.vstack(
                                    [result_tmp["gen"], gen_data_for_failed_island]) if result_tmp[
                                    "gen"].size else gen_data_for_failed_island
                            if branch_data_for_failed_island_final_struct.size > 0:
                                # 在 vstack 前再次确认列数一致性
                                if result_tmp["branch"].size > 0 and result_tmp["branch"].shape[1] != \
                                        branch_data_for_failed_island_final_struct.shape[1]:
                                    print(
                                        f"警告: 失败孤岛支路与result_tmp支路列数不匹配! tmp:{result_tmp['branch'].shape[1]}, new:{branch_data_for_failed_island_final_struct.shape[1]}")
                                else:
                                    result_tmp["branch"] = np.vstack(
                                        [result_tmp["branch"], branch_data_for_failed_island_final_struct]) if \
                                        result_tmp["branch"].size else branch_data_for_failed_island_final_struct
                    else:
                        # if this is NOT a meaningful island!
                        all_islands_solvable = False
                        voltageAngles[CC_Index[:, 0]] = 0
                        ppc_island["gen"][:, [PG, QG]] = 0
                        ppc_island["bus"][:, [PD, QD, 4]] = 0
                        voltageAngles[CC_Index[:, 0]] = np.array([0] * len(CC_Index[:, 0]))
                        result_tmp["bus"] = np.vstack([result_tmp["bus"], ppc_island["bus"]]) if result_tmp["bus"].size else ppc_island["bus"]
                        result_tmp["gen"] = np.vstack([result_tmp["gen"], ppc_island["gen"]]) if result_tmp["gen"].size else ppc_island["gen"]
                        temp1 = ppc_island["branch"][:, 0:ppc_island["branch"].shape[1] - 1]
                        temp2 = np.zeros((ppc_island["branch"].shape[0], 4))
                        temp3 = ppc_island["branch"][:, ppc_island["branch"].shape[1] - 1]
                        temp3 = np.reshape(temp3, (-1, 1))
                        temp = np.concatenate((temp1, temp2, temp3), axis=1)
                        result_tmp["branch"] = np.vstack([result_tmp["branch"], temp]) if result_tmp["branch"].size else temp
            result["bus"] = result_tmp["bus"][result_tmp["bus"][:, 0].argsort()]
            result["gen"] = result_tmp["gen"][result_tmp["gen"][:, 0].argsort()]
            result["branch"] = result_tmp["branch"][result_tmp["branch"][:, 17].argsort()]
        else:# S=1
            CC_Index = np.argwhere(C == 1)
            system_can_be_solved = self.ensure_slack_bus(ppc)
            if system_can_be_solved:
                result, success_flag = self._solve_dc(ppc)
                result_tmp = copy.deepcopy(result)
                if success_flag:
                    voltageAngles[:] = result["bus"][:,8]
                    temp = ppc["branch"][:, 13]  # indices
                    temp = np.expand_dims(temp, axis=1)
                    result["branch"] = np.concatenate([result["branch"], temp], axis=1)
                    result["branch"] = result["branch"][result["branch"][:, 17].argsort()]
                    # 为整个系统计算并更新eb值
                    if self.work_mode == 'train' or self.work_mode == 'evaluate':
                        self._calculate_and_update_edge_map(ppc, eb_map_original_idx_to_value,result)
                else:
                    ppc_island = copy.deepcopy(ppc)
                    all_islands_solvable = False
                    voltageAngles[CC_Index[:, 0]] = 0.0
                    # 1. 处理母线数据 (基于 ppc_island)
                    bus_data_for_failed_island = np.copy(ppc_island['bus'])
                    bus_data_for_failed_island[:, VA] = 0.0  # 设置默认相角
                    # 假设所有负荷丢失 (或者根据你的策略调整PD, QD)
                    bus_data_for_failed_island[:, PD] = 0.0
                    bus_data_for_failed_island[:, QD] = 0.0
                    # 2. 处理发电机数据 (基于 ppc_island)
                    gen_data_for_failed_island = np.copy(ppc_island['gen'])
                    if gen_data_for_failed_island.size > 0:  # 检查是否有发电机
                        gen_data_for_failed_island[:, PG] = 0.0  # 设置有功出力为0
                        gen_data_for_failed_island[:, QG] = 0.0  # 设置无功出力为0
                    # 3. 处理支路数据 (基于 ppc_island) 并设置eb=0
                    branch_data_for_failed_island_final_struct = np.array([])  # 初始化
                    if ppc_island['branch'].shape[0] > 0:
                        num_cols_ref = 0
                        if result_tmp["branch"].size > 0:
                            num_cols_ref = result_tmp["branch"].shape[1]
                        elif 'result' in locals() and result["branch"].size > 0 and \
                                result["branch"].shape[1] > 17:  # 从主result获取
                            num_cols_ref = result["branch"].shape[1]
                        else:
                            num_cols_ref = QT + 1 + 1  # 标准列数 + 1 (为我们附加的原始索引)
                        branch_data_for_failed_island_placeholder = np.zeros((ppc_island['branch'].shape[0], num_cols_ref))
                        branch_data_for_failed_island_placeholder[:, F_BUS] = ppc_island['branch'][:, F_BUS]
                        branch_data_for_failed_island_placeholder[:, T_BUS] = ppc_island['branch'][:, T_BUS]
                        branch_data_for_failed_island_placeholder[:, BR_STATUS] = ppc_island['branch'][:, BR_STATUS]
                        if ppc_island['branch'].shape[1] >= 6:  # 确保有这些列
                            branch_data_for_failed_island_placeholder[:, 2:6] = ppc_island['branch'][:, 2:6]
                        # 关键：将原始线路索引放在最后一列
                        branch_data_for_failed_island_placeholder[:, -1] = ppc_island['branch'][:, 13]  # 原始索引
                        branch_data_for_failed_island_final_struct = branch_data_for_failed_island_placeholder
                        # 设置该失败孤岛所有支路的 eb 值为 0
                        if self.work_mode == 'train' or self.work_mode == 'evaluate':
                            for i in range(ppc_island['branch'].shape[0]):
                                original_line_idx = int(ppc_island['branch'][i, 13])  # 第13列是原始线路索引
                                eb_map_original_idx_to_value[original_line_idx] = 0.0
                    # 4. 合并到 result_tmp
                    if bus_data_for_failed_island.size > 0:
                        result_tmp["bus"] = np.vstack(
                            [result_tmp["bus"], bus_data_for_failed_island]) if result_tmp[
                            "bus"].size else bus_data_for_failed_island
                    if gen_data_for_failed_island.size > 0:
                        result_tmp["gen"] = np.vstack(
                            [result_tmp["gen"], gen_data_for_failed_island]) if result_tmp[
                            "gen"].size else gen_data_for_failed_island
                    if branch_data_for_failed_island_final_struct.size > 0:
                        # 在 vstack 前再次确认列数一致性
                        if result_tmp["branch"].size > 0 and result_tmp["branch"].shape[1] != \
                                branch_data_for_failed_island_final_struct.shape[1]:
                            print(f"警告: 失败孤岛支路与result_tmp支路列数不匹配! tmp:{result_tmp['branch'].shape[1]}, new:{branch_data_for_failed_island_final_struct.shape[1]}")
                        else:
                            result_tmp["branch"] = np.vstack(
                                [result_tmp["branch"], branch_data_for_failed_island_final_struct]) if \
                                result_tmp["branch"].size else branch_data_for_failed_island_final_struct
            else:
                result['success'] = 0
                result['bus'][:, VA] = 0
                if result['branch'].size > 0:
                    result['branch'][:, PF] = 0

        ppc['bus'] = result['bus'].copy()
        ppc['gen'] = result['gen'].copy()
        for index in range(result["branch"].shape[0]):
            if np.isnan(result["branch"][index, 13]):
                result["branch"][index, 13] = 0
                result["branch"][index, 15] = 0
        Node_index = np.zeros((adjacency.shape[0], 1))
        for index in range(adjacency.shape[0]):
            Node_index[index, 0] = index
        # Checking Overloads
        flow_vector = np.absolute(result["branch"][:, 13])  # the length of the vector depends on how many lines are there in the current ppc
        powerFlow = np.zeros((ppc["bus"].shape[0], ppc["bus"].shape[0]))
        for index in range(flow_vector.shape[0]):
            powerFlow[int(result["branch"][index, 0]) - 1, int(result["branch"][index, 1]) - 1] = flow_vector[index]
            powerFlow[int(result["branch"][index, 1]) - 1, int(result["branch"][index, 0]) - 1] = flow_vector[index]
        tempur = alpha * np.absolute(powerFlow)  # updated (N x N) matrix of the absolute power-flows (new "modified" ppc)
        overload = np.max(np.multiply(tempur > capacity, adjacency))
        adjacency = np.multiply(tempur <= capacity, adjacency)
        # use this to check for overloads and remove the appropriate lines from ppc!
        relevant_indices = np.argwhere(link_flag_vector == 1)  # original line indices where overloads could potentially occur
        condition = flow_vector > np.squeeze(capacity_vector[relevant_indices[:,0]])  # coz of the argsort feature applied previously, LHS RHS comparison makes sence.
        fail_index = np.argwhere(condition == True)
        fail_index = fail_index.astype(int)  # mind you, the indices obtained from the 'argwhere' function are not the REAL overloaded line indices. They act as input to the 13th column of PPC to figure out which line is ACTUALLY in outage.
        if fail_index.shape[0] == 0:
            gen_shed = start_gen - np.sum(result["gen"][:, 1])
            load_shed = start_load - np.maximum(result["bus"][:, PD], 0).sum()
        else:
            overload = 1
            cascade_rounds = 0
            max_cascade_rounds = len(ppc['branch']) + 1
            while overload:
                cascade_rounds += 1
                if cascade_rounds > max_cascade_rounds:
                    raise RuntimeError('DC cascade exceeded finite line-removal bound')
                flow_vector = np.absolute(result["branch"][:, 13])
                powerFlow = np.zeros((ppc["bus"].shape[0], ppc["bus"].shape[0]))
                for index in range(flow_vector.shape[0]):
                    powerFlow[int(result["branch"][index, 0]) - 1, int(result["branch"][index, 1]) - 1] = flow_vector[index]
                    powerFlow[int(result["branch"][index, 1]) - 1, int(result["branch"][index, 0]) - 1] = flow_vector[index]
                tempur = alpha * np.absolute(powerFlow)
                overload = np.max(np.multiply(tempur > capacity, adjacency))
                adjacency = np.multiply(tempur <= capacity, adjacency)
                relevant_indices = np.argwhere(link_flag_vector == 1)
                condition = flow_vector > np.squeeze(capacity_vector[relevant_indices[:, 0]])
                fail_index = np.argwhere(condition == True)
                fail_index = fail_index.astype(int)
                if not len(fail_index):
                    raise RuntimeError('DC cascade continuation without a declared overloaded line')
                # find the true index associated with the failed transmission line!
                tmp_index = ppc["branch"][fail_index, 13]
                tmp_index = tmp_index.astype(int)  # now these represent the original indices to be removed.
                if tmp_index.shape[0] > 0:
                    link_flag_vector[tmp_index, 0] = 0
                for t in range(tmp_index.shape[0]):
                    ppc["branch"] = np.delete(ppc["branch"], (np.argwhere(ppc["branch"][:, 13] == tmp_index[t])),axis=0)
                link_row = ppc["branch"][:, 0]  # branch FROM
                link_row = np.expand_dims(link_row, axis=1)
                link_column = ppc["branch"][:, 1]  # branch TO
                link_column = np.expand_dims(link_column, axis=1)
                # BFS traversal for connected components! Python not detecting single node islands!
                link_row = link_row.astype(int)
                link_column = link_column.astype(int)
                S, C = self.conncomp(ppc, link_row, link_column)
                # Load Shedding
                if S > 1:
                    result_tmp = copy.deepcopy(result)
                    result_tmp["bus"] = np.array([])
                    result_tmp["gen"] = np.array([])
                    result_tmp["branch"] = np.array([])
                    for index in range(1, S + 1):
                        CC_Index = np.argwhere(
                            C == index)  # (-, 2) 2-D indices of numpy array satisfying given condition
                        CC_Load = ppc["bus"][CC_Index[:, 0], 2]  # (-,  )
                        CC_Gen = np.array([])
                        CC_Gen_Index = np.array([])  # (-,  )
                        # finding generators and generators indices in this island!
                        for j in range(ppc["gen"][:, 0].shape[0]):
                            if ppc["gen"][j, GEN_BUS] in ppc["bus"][CC_Index[:, 0], BUS_I] and ppc["gen"][j, GEN_STATUS] > 0:
                                CC_Gen = np.append(CC_Gen, ppc["gen"][j, 1])
                                CC_Gen_Index = np.append(CC_Gen_Index, j)
                        CC_Gen_Index = CC_Gen_Index.astype(int)
                        # controlled load-generation balance in each island!
                        self._balance_island(ppc, CC_Index[:, 0], CC_Gen_Index)
                        ppc_island = copy.deepcopy(ppc)
                        # 在为孤岛创建副本后，净化掉继承自父网络的PyPower内部映射字段。
                        # 这会强制对每个孤岛子系统进行正确的、全新的内部重新编号。
                        ppc_island = copy.deepcopy(ppc)
                        if 'i2e' in ppc_island:
                            del ppc_island['i2e']
                        if 'e2i' in ppc_island:
                            del ppc_island['e2i']
                        if 'order' in ppc_island:
                            del ppc_island['order']
                        ppc_island["bus"] = ppc["bus"][CC_Index[:, 0], :]
                        ppc_island["gen"] = ppc["gen"][CC_Gen_Index, :]
                        ppc_island["gencost"] = ppc["gencost"][CC_Gen_Index, :]
                        # assigning slack bus to the island if original not present to successfully solve power-flow!
                        if np.argwhere(ppc_island["bus"][:, 1] == 3).shape[0] == 0 and ppc_island["bus"][:, 1].shape[
                            0] > 1:
                            island_slack_set = np.argwhere(ppc_island["bus"][:, 2] == min(ppc_island["bus"][:, 2]))
                            island_slack = island_slack_set[0].item()
                            ppc_island["bus"][island_slack, 1] = 3
                        CC_Branch_Index = np.array([])
                        for t in range(ppc["branch"].shape[0]):
                            if np.argwhere(ppc_island["bus"][:, 0] == ppc["branch"][t, 0]).shape[0] > 0 and \
                                    np.argwhere(ppc_island["bus"][:, 0] == ppc["branch"][t, 1]).shape[0] > 0:
                                CC_Branch_Index = np.append(CC_Branch_Index, t)
                        CC_Branch_Index = CC_Branch_Index.astype(int)
                        ppc_island["branch"] = ppc["branch"][CC_Branch_Index, :]
                        if ppc_island["bus"].shape[0] != 0 and ppc_island["gen"].shape[0] != 0:
                            # if this is a meaningful island!!
                            result_island, success_flag = self._solve_dc(ppc_island)
                            if success_flag:
                                voltageAngles[CC_Index[:, 0]] = result_island["bus"][:, 8]
                                temp = ppc_island["branch"][:, 13]
                                temp = np.expand_dims(temp, axis=1)
                                result_island["branch"] = np.concatenate([result_island["branch"], temp], axis=1)
                                result_tmp["bus"] = np.vstack([result_tmp["bus"], result_island["bus"]]) if result_tmp[
                                    "bus"].size else result_island["bus"]
                                result_tmp["gen"] = np.vstack([result_tmp["gen"], result_island["gen"]]) if result_tmp[
                                    "gen"].size else result_island["gen"]
                                result_tmp["branch"] = np.vstack([result_tmp["branch"], result_island["branch"]]) if \
                                    result_tmp["branch"].size else result_island["branch"]
                            else:
                                all_islands_solvable = False
                                voltageAngles[CC_Index[:, 0]] = 0.0
                                # 1. 处理母线数据 (基于 ppc_island)
                                bus_data_for_failed_island = np.copy(ppc_island['bus'])
                                bus_data_for_failed_island[:, VA] = 0.0  # 设置默认相角
                                # 假设所有负荷丢失 (或者根据你的策略调整PD, QD)
                                bus_data_for_failed_island[:, PD] = 0.0
                                bus_data_for_failed_island[:, QD] = 0.0
                                # 2. 处理发电机数据 (基于 ppc_island)
                                gen_data_for_failed_island = np.copy(ppc_island['gen'])
                                if gen_data_for_failed_island.size > 0:  # 检查是否有发电机
                                    gen_data_for_failed_island[:, PG] = 0.0  # 设置有功出力为0
                                    gen_data_for_failed_island[:, QG] = 0.0  # 设置无功出力为0
                                # 3. 处理支路数据 (基于 ppc_island) 并设置eb=0
                                branch_data_for_failed_island_final_struct = np.array([])  # 初始化
                                if ppc_island['branch'].shape[0] > 0:
                                    num_cols_ref = 0
                                    if result_tmp["branch"].size > 0:
                                        num_cols_ref = result_tmp["branch"].shape[1]
                                    elif 'result' in locals() and result["branch"].size > 0 and \
                                            result["branch"].shape[1] > 17:  # 从主result获取
                                        num_cols_ref = result["branch"].shape[1]
                                    else:
                                        num_cols_ref = QT + 2
                                    branch_data_for_failed_island_placeholder = np.zeros(
                                        (ppc_island['branch'].shape[0], num_cols_ref))
                                    branch_data_for_failed_island_placeholder[:, F_BUS] = ppc_island['branch'][:, F_BUS]
                                    branch_data_for_failed_island_placeholder[:, T_BUS] = ppc_island['branch'][:, T_BUS]
                                    branch_data_for_failed_island_placeholder[:, BR_STATUS] = ppc_island['branch'][:, BR_STATUS]
                                    if ppc_island['branch'].shape[1] >= 6:  # 确保有这些列
                                        branch_data_for_failed_island_placeholder[:, 2:6] = ppc_island['branch'][:, 2:6]
                                    # 关键：将原始线路索引放在最后一列
                                    branch_data_for_failed_island_placeholder[:, -1] = ppc_island['branch'][:, 13]  # 原始索引
                                    branch_data_for_failed_island_final_struct = branch_data_for_failed_island_placeholder
                                    # 设置该失败孤岛所有支路的 eb 值为 0
                                    if self.work_mode == 'train' or self.work_mode == 'evaluate':
                                        for i in range(ppc_island['branch'].shape[0]):
                                            original_line_idx = int(ppc_island['branch'][i, 13])  # 第13列是原始线路索引
                                            eb_map_original_idx_to_value[original_line_idx] = 0.0
                                # 4. 合并到 result_tmp
                                if bus_data_for_failed_island.size > 0:
                                    result_tmp["bus"] = np.vstack([result_tmp["bus"], bus_data_for_failed_island]) if result_tmp["bus"].size else bus_data_for_failed_island
                                if gen_data_for_failed_island.size > 0:
                                    result_tmp["gen"] = np.vstack([result_tmp["gen"], gen_data_for_failed_island]) if result_tmp["gen"].size else gen_data_for_failed_island
                                if branch_data_for_failed_island_final_struct.size > 0:
                                    # 在 vstack 前再次确认列数一致性
                                    if result_tmp["branch"].size > 0 and result_tmp["branch"].shape[1] != \
                                            branch_data_for_failed_island_final_struct.shape[1]:
                                        print(f"警告: 失败孤岛支路与result_tmp支路列数不匹配! tmp:{result_tmp['branch'].shape[1]}, new:{branch_data_for_failed_island_final_struct.shape[1]}")
                                    else:
                                        result_tmp["branch"] = np.vstack(
                                            [result_tmp["branch"], branch_data_for_failed_island_final_struct]) if \
                                            result_tmp["branch"].size else branch_data_for_failed_island_final_struct
                        else:
                            # if this is NOT a meaningful island!
                            ppc_island["gen"][:, [PG, QG]] = 0
                            ppc_island["bus"][:, [PD, QD, 4]] = 0
                            voltageAngles[CC_Index[:, 0]] = np.array([0] * len(CC_Index[:, 0]))
                            result_tmp["bus"] = np.vstack([result_tmp["bus"], ppc_island["bus"]]) if result_tmp[
                                "bus"].size else ppc_island["bus"]
                            result_tmp["gen"] = np.vstack([result_tmp["gen"], ppc_island["gen"]]) if result_tmp[
                                "gen"].size else ppc_island["gen"]
                            temp1 = ppc_island["branch"][:, 0:ppc_island["branch"].shape[1] - 1]
                            temp2 = np.zeros((ppc_island["branch"].shape[0], 4))
                            temp3 = ppc_island["branch"][:, ppc_island["branch"].shape[1] - 1]
                            temp3 = np.reshape(temp3, (-1, 1))
                            temp = np.concatenate((temp1, temp2, temp3), axis=1)
                            result_tmp["branch"] = np.vstack([result_tmp["branch"], temp]) if result_tmp[
                                "branch"].size else temp
                    result["bus"] = result_tmp["bus"][result_tmp["bus"][:, 0].argsort()]
                    result["gen"] = result_tmp["gen"][result_tmp["gen"][:, 0].argsort()]
                    result["branch"] = result_tmp["branch"][result_tmp["branch"][:, 17].argsort()]
                else:
                    result, success_flag = self._solve_dc(ppc)
                    if success_flag:
                        voltageAngles[:] = result["bus"][:, 8]
                        temp = ppc["branch"][:, 13]
                        temp = np.expand_dims(temp, axis=1)
                        result["branch"] = np.concatenate([result["branch"], temp], axis=1)
                        result["branch"] = result["branch"][result["branch"][:, 17].argsort()]
                    else:
                        all_islands_solvable = False
                        voltageAngles[CC_Index[:, 0]] = 0.0
                        # 1. 处理母线数据 (基于 ppc_island)
                        bus_data_for_failed_island = np.copy(ppc_island['bus'])
                        bus_data_for_failed_island[:, VA] = 0.0  # 设置默认相角
                        # 假设所有负荷丢失 (或者根据你的策略调整PD, QD)
                        bus_data_for_failed_island[:, PD] = 0.0
                        bus_data_for_failed_island[:, QD] = 0.0
                        # 2. 处理发电机数据 (基于 ppc_island)
                        gen_data_for_failed_island = np.copy(ppc_island['gen'])
                        if gen_data_for_failed_island.size > 0:  # 检查是否有发电机
                            gen_data_for_failed_island[:, PG] = 0.0  # 设置有功出力为0
                            gen_data_for_failed_island[:, QG] = 0.0  # 设置无功出力为0
                        # 3. 处理支路数据 (基于 ppc_island) 并设置eb=0
                        branch_data_for_failed_island_final_struct = np.array([])  # 初始化
                        if ppc_island['branch'].shape[0] > 0:
                            num_cols_ref = 0
                            if result_tmp["branch"].size > 0:
                                num_cols_ref = result_tmp["branch"].shape[1]
                            elif 'result' in locals() and result["branch"].size > 0 and \
                                    result["branch"].shape[1] > 17:  # 从主result获取
                                num_cols_ref = result["branch"].shape[1]
                            else:
                                num_cols_ref = QT + 2
                            branch_data_for_failed_island_placeholder = np.zeros(
                                (ppc_island['branch'].shape[0], num_cols_ref))
                            branch_data_for_failed_island_placeholder[:, F_BUS] = ppc_island['branch'][:, F_BUS]
                            branch_data_for_failed_island_placeholder[:, T_BUS] = ppc_island['branch'][:, T_BUS]
                            branch_data_for_failed_island_placeholder[:, BR_STATUS] = ppc_island['branch'][:, BR_STATUS]
                            if ppc_island['branch'].shape[1] >= 6:  # 确保有这些列
                                branch_data_for_failed_island_placeholder[:, 2:6] = ppc_island['branch'][:, 2:6]
                            # 关键：将原始线路索引放在最后一列
                            branch_data_for_failed_island_placeholder[:, -1] = ppc_island['branch'][:, 13]  # 原始索引
                            branch_data_for_failed_island_final_struct = branch_data_for_failed_island_placeholder
                            # 设置该失败孤岛所有支路的 eb 值为 0
                            if self.work_mode == 'train' or self.work_mode == 'evaluate':
                                for i in range(ppc_island['branch'].shape[0]):
                                    original_line_idx = int(ppc_island['branch'][i, 13])  # 第13列是原始线路索引
                                    eb_map_original_idx_to_value[original_line_idx] = 0.0
                        # 4. 合并到 result_tmp
                        if bus_data_for_failed_island.size > 0:
                            result_tmp["bus"] = np.vstack(
                                [result_tmp["bus"], bus_data_for_failed_island]) if result_tmp[
                                "bus"].size else bus_data_for_failed_island
                        if gen_data_for_failed_island.size > 0:
                            result_tmp["gen"] = np.vstack(
                                [result_tmp["gen"], gen_data_for_failed_island]) if result_tmp[
                                "gen"].size else gen_data_for_failed_island
                        if branch_data_for_failed_island_final_struct.size > 0:
                            # 在 vstack 前再次确认列数一致性
                            if result_tmp["branch"].size > 0 and result_tmp["branch"].shape[1] != \
                                    branch_data_for_failed_island_final_struct.shape[1]:
                                print(
                                    f"警告: 失败孤岛支路与result_tmp支路列数不匹配! tmp:{result_tmp['branch'].shape[1]}, new:{branch_data_for_failed_island_final_struct.shape[1]}")
                                # 在此可以考虑如何处理，例如尝试调整列数或跳过追加
                            else:
                                result_tmp["branch"] = np.vstack(
                                    [result_tmp["branch"], branch_data_for_failed_island_final_struct]) if \
                                    result_tmp["branch"].size else branch_data_for_failed_island_final_struct
                ppc['bus'] = result['bus'].copy()
                ppc['gen'] = result['gen'].copy()
                for index in range(result["branch"].shape[0]):
                    if np.isnan(result["branch"][index, 13]):
                        result["branch"][index, 13] = 0
                        result["branch"][index, 15] = 0
                tempur = np.multiply(tempur, adjacency)
                gen_shed = start_gen - np.sum(result["gen"][:, 1])
                load_shed = start_load - np.maximum(result["bus"][:, PD], 0).sum()
                # Recompute the continuation condition after the newly solved
                # cascade round. The earlier adjacency update has already
                # cleared this round's trips, so its flag cannot decide whether
                # the new flows overload other lines.
                overload = bool(np.any(np.abs(result['branch'][:, PF]) > result['branch'][:, RATE_A]))
        if result["branch"].shape[0] > 0:
            powerFlowVector = result["branch"][:, 13]
            if self.work_mode == 'train' or self.work_mode == 'evaluate':
                if self.num_edge_feature == 1:
                    eb_vector_final = np.zeros(result["branch"].shape[0])
                else:
                    eb_vector_final = np.zeros((result["branch"].shape[0], self.num_edge_feature))
                for i_branch in range(result["branch"].shape[0]):
                    original_idx = int(result["branch"][i_branch, 17])
                    eb_vector_final[i_branch] = eb_map_original_idx_to_value.get(original_idx, 0.0)
        else:
            powerFlowVector = np.array([])
            if self.work_mode == 'train' or self.work_mode == 'evaluate':
                eb_vector_final = np.array([])
        if self.work_mode == 'train' or self.work_mode == 'evaluate':
            return (powerFlowVector, eb_vector_final, ppc, adjacency, S, gen_shed, load_shed, link_flag_vector)
        else:
            return (powerFlowVector, ppc, adjacency, S, gen_shed, load_shed, link_flag_vector)
