





def read_esn_from_txt(file_path):
    '''Cette fonction va lire un fichier d'esn moteur brute from txt'''
    with open(file_path, 'r') as f:
        ids = f.read().splitlines()
    return ids

def find_all_id_from_esn(L_id,L_esn):
    '''Cette fonction va trouver tous les id moteur à partir d'une liste d'esn'''
    id_from_esn = []
    for esn in L_esn:
        compte = 0
        for id in L_id:
            if esn in id:
                compte += 1
                id_from_esn.append(id)
        if compte == 0:
            print(f"Splitting routing Warning: ESN {esn} not found in any engine ID.")
    return id_from_esn


def get_id_length_from_fleet(fleet_dict):
    '''Cette fonction va retourner un dictionnaire avec les id moteur et la longueur de leur dataframe'''
    id_length = {}
    for engine_id, df in fleet_dict.items():
        id_length[engine_id] = len(df)
    return id_length

def get_size_from_id_length(id_length, cfg):
    '''Calcul le nombre de ligne global dans le fleet, puis le nombre de ligne a avoir dans chaque sous jeu de donnée selon la cfg '''
    sum_length = sum(id_length.values())
    train_size = int(sum_length * cfg['data_split']['train_ratio'])
    valid_size = int(sum_length * cfg['data_split']['valid_ratio'])
    test_size = sum_length - train_size - valid_size
    return train_size, valid_size, test_size



def init_splitting_by_test_obligation(id_lenght, test_size, engine_ids_must_be_in_test):
    list_id_test_init = []
    for engine_id in engine_ids_must_be_in_test:
        if engine_id in list(id_lenght.keys()):
            if id_lenght[engine_id] > test_size:
                print(f"Splitting routing Warning: Engine ID {engine_id} specified for test split has length {id_lenght[engine_id]} which exceeds the remaining test size {test_size}. This engine will be included in the test split, but the test size will be exceeded.")
            
            list_id_test_init.append(engine_id)
            test_size -= id_lenght[engine_id]
            # on enleve la clé du dictionnaire pour ne pas la prendre en compte dans les étapes suivantes
            del id_lenght[engine_id]
        else:
            print(f"Splitting routing Warning: Engine ID {engine_id} specified for test split not found in fleet data.")
    return list_id_test_init 



def splitting_by_id_length(id_lenght, train_size, valid_size, test_size, list_id_test_init):
    import random
    list_id_train, list_id_valid, list_id_test = [], [], list_id_test_init.copy()
    while len(list(id_lenght.keys())) > 0:
        print(len(list(id_lenght.keys())))
        # check qui a le plus de ligne restante à assigner

        if train_size >= valid_size and train_size >= test_size:
            # on assigner une ligne au train
            engine_id = random.choice(list(id_lenght.keys()))
            list_id_train.append(engine_id)
            train_size -= id_lenght[engine_id]
            del id_lenght[engine_id]

        elif valid_size >= train_size and valid_size >= test_size:
            # on assigner une ligne au valid
            engine_id = random.choice(list(id_lenght.keys()))
            list_id_valid.append(engine_id)
            valid_size -= id_lenght[engine_id]
            del id_lenght[engine_id]

        else:
            # on assigner une ligne au test
            engine_id = random.choice(list(id_lenght.keys()))
            list_id_test.append(engine_id)
            test_size -= id_lenght[engine_id]
            del id_lenght[engine_id]

    return list_id_train, list_id_valid, list_id_test


def get_fleet_from_id_list(fleet_dict, list_id):
    '''Cette fonction va retourner un dictionnaire avec les id moteur et leur dataframe à partir d'une liste d'id'''
    fleet_sub = {}
    for engine_id in list_id:
        if engine_id in fleet_dict:
            fleet_sub[engine_id] = fleet_dict[engine_id]
        else:
            print(f"Splitting routing Warning: Engine ID {engine_id} specified for split not found in fleet data.")
    return fleet_sub

def manage_split(data_fleet,cfg):
    '''Cette focntion va faire le split train/valid/test à partir de la config yaml, elle se base sur une config de ratio + ESN moteur dont les id seront forcément dans le test'''

    import random
    random.seed(cfg['data_split']['random_seed'])
    train_ratio = cfg['data_split']['train_ratio']
    valid_ratio = cfg['data_split']['valid_ratio']
    test_ratio = cfg['data_split']['test_ratio']
    if not abs(train_ratio + valid_ratio + test_ratio - 1.0) < 1e-6:
        raise ValueError("Splitting routing Error: Ratios of splitting train/valid/test must sum to 1.0")
    
    
    if cfg['data_split']['who']=='basic':
        keys = list(data_fleet.keys())
        random.shuffle(keys)

        n = len(keys)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)

        list_id_train = keys[:n_train]
        list_id_valid = keys[n_train:n_train + n_val]
        list_id_test = keys[n_train + n_val:]
    if cfg['data_split']['who']=='by_entier_engine':
        from collections import defaultdict
        
        keys = list(data_fleet.keys())
        engines_to_subkeys = defaultdict(list)

        for key in keys:
            engine_id = key.rsplit("_", 1)[0]
            engines_to_subkeys[engine_id].append(key)

        # Liste des moteurs physiques
        engine_ids = list(engines_to_subkeys.keys())
        random.shuffle(engine_ids)

        n = len(engine_ids)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)

        train_engines = engine_ids[:n_train]
        valid_engines = engine_ids[n_train:n_train + n_val]
        test_engines = engine_ids[n_train + n_val:]

        # On récupère toutes les sous-clés associées à chaque moteur
        list_id_train = [
            subkey
            for engine_id in train_engines
            for subkey in engines_to_subkeys[engine_id]
        ]

        list_id_valid = [
            subkey
            for engine_id in valid_engines
            for subkey in engines_to_subkeys[engine_id]
        ]

        list_id_test = [
            subkey
            for engine_id in test_engines
            for subkey in engines_to_subkeys[engine_id]
        ]

    else:
        # on récupère les moteurs qui doivent forcément être dans le test (si y en a)
        engine_must_be_in_test = cfg['data_split'].get('engine_must_be_in_test', False)
        path_esn_must_be_in_test = cfg['data_split'].get('path_ESN_must_be_in_test', None)

        if engine_must_be_in_test and path_esn_must_be_in_test is not None:
            esn_must_be_in_test = read_esn_from_txt(path_esn_must_be_in_test)
            engine_ids_must_be_in_test = find_all_id_from_esn(list(data_fleet.keys()), esn_must_be_in_test)


        id_lenght=get_id_length_from_fleet(data_fleet)
        train_size, valid_size, test_size = get_size_from_id_length(id_lenght, cfg)
        print('titi')
        list_id_test_init = init_splitting_by_test_obligation(id_lenght, test_size, engine_ids_must_be_in_test) if engine_must_be_in_test else []
        
        print('toto')
        list_id_train, list_id_valid, list_id_test = splitting_by_id_length(id_lenght, train_size, valid_size, test_size, list_id_test_init)
        
    fleet_train = get_fleet_from_id_list(data_fleet, list_id_train)
    fleet_valid = get_fleet_from_id_list(data_fleet, list_id_valid)
    fleet_test = get_fleet_from_id_list(data_fleet, list_id_test)
    
    return fleet_train, fleet_valid, fleet_test

