import logging
from prettytable import PrettyTable, TableStyle

def get_logger(args):
    logger = logging.getLogger(__name__)
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        filename=f"./log/{args.dn}_{args.nb}_{args.lg}.log",
        filemode="w",
    )
    sys_hd = logging.StreamHandler()
    sys_hd.setLevel(logging.WARNING)
    logger.addHandler(sys_hd)
    logger.info(args)
    return logger

def create_table(head):
    t = PrettyTable()
    t.set_style(TableStyle.PLAIN_COLUMNS)
    t.align = 'r'
    t.field_names = head
    return t

def info_t(lg, it, tag, fm):
    it.float_format = fm
    infos = f'>>>{tag}:\n' + it.get_string()
    for info in infos.split('\n'): lg.info(info)