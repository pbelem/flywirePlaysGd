from pathlib import Path
import struct
import numpy as np

# 1. Carrega as predições geradas pela rede
predictions = np.load("data/processed/flywire_predicted_actions.npy")

# 2. Lê o arquivo GDR2 funcional como base
template_path = Path("data/raw/backontrack.gdr2")
output_path = Path("data/processed/flywire_backontrack.gdr2")

with open(template_path, "rb") as f:
    raw_bytes = f.read()

# O cabeçalho termina após a declaração do nome da fase e dados de inicialização
# Procuramos o padrão da string da fase para achar o offset
level_name = b"Back On Track\x00"
offset = raw_bytes.find(level_name)

if offset == -1:
    raise ValueError("Assinatura do nível não encontrada no arquivo template.")

# Pula o nome do nível e os bytes de configuração da física inicial (offsets do GDR2)
# Geralmente os inputs começam cerca de 16 a 24 bytes após a string do nível
header_end = offset + len(level_name) + 12

print(f"Cabeçalho preservado até o byte: {header_end}")
header = raw_bytes[:header_end]

# 3. Empacota os novos inputs gerados pelo conectoma
events = []
current_state = 0.0

for frame, state in enumerate(predictions):
    if state != current_state:
        # Formato de cada evento: uint32 frame, uint8 button (1=pulo), uint8 p2 (0), uint8 down (1/0)
        events.append(struct.pack("<IBBB", int(frame), 1, 0, 1 if state == 1.0 else 0))
        current_state = state

input_payload = b"".join(events)

# 4. Escreve o novo .gdr2 preservando a assinatura do Mega Hack
with open(output_path, "wb") as f:
    f.write(header + input_payload)

print(f"Arquivo gerado com sucesso em: {output_path}")
print(f"Total de ações injetadas: {len(events)}")