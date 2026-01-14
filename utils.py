import os, os.path

def safe_open_w(folder, filename, mode='wb'):
    ''' Open "path" for writing, creating any parent directories as needed.
    '''
    os.makedirs(folder, exist_ok=True)
    return open(f'{folder}/{filename}', mode)