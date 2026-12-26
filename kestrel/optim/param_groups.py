from torch import nn

from kestrel.model.attention import GQAttention
from kestrel.model.expert import SwiGLUExpert
from kestrel.model.model import Kestrel
from kestrel.model.moe import MoE
from kestrel.model.norm import RMSNorm


def split_params(model: Kestrel) -> dict[str, list[nn.Parameter]]:
    """Разбивает ВСЕ параметры модели на три группы: 'matrix', 'vector_decay' и 'no_decay'.

    Состав групп -- таблица 3 в TECH_REPORT.md (раздел 4.1); заметки по реализации -- приложение A.5.
    Возвращает словарь ровно с этими тремя ключами; значения -- списки параметров. Группы не
    пересекаются и вместе покрывают model.parameters(); если какой-то параметр не попал ни в одну
    группу, бросает ValueError.
    """
    groups = {"matrix": [], "vector_decay": [], "no_decay": []}
    group_by_id = {
        id(model.embed.weight): "no_decay",
        id(model.lm_head.weight): "vector_decay",
    }
    for module in model.modules():
        if isinstance(module, RMSNorm):
            group_by_id[id(module.weight)] = "no_decay"
        elif isinstance(module, MoE):
            group_by_id[id(module.router.weight)] = "vector_decay"
        elif isinstance(module, GQAttention):
            for projection in (module.q_proj, module.k_proj, module.v_proj, module.o_proj):
                group_by_id[id(projection.weight)] = "matrix"
        elif isinstance(module, SwiGLUExpert):
            for projection in (module.w_gate, module.w_up, module.w_down):
                group_by_id[id(projection.weight)] = "matrix"

    for name, param in model.named_parameters():
        group = group_by_id.get(id(param))
        if group is None:
            raise ValueError(f"Для параметра {name} не задана группа оптимизатора")
        groups[group].append(param)

    return groups
