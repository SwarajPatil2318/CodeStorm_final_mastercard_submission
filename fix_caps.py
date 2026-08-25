import re

with open('backend/engines/graph_engine.py', 'r') as f:
    text = f.read()
    
text = text.replace('PaymentRail.RTP.value:', 'PaymentRail.RTP:')
text = text.replace('PaymentRail.P2P.value:', 'PaymentRail.P2P:')
text = text.replace('PaymentRail.UPI.value:', 'PaymentRail.UPI:')
text = text.replace('PaymentRail.WIRE.value:', 'PaymentRail.WIRE:')
text = text.replace('PaymentRail.CARD_CNP.value:', 'PaymentRail.CARD_CNP:')
text = text.replace('PaymentRail.CARD_CP.value:', 'PaymentRail.CARD_CP:')
text = text.replace('PaymentRail.ACH.value:', 'PaymentRail.ACH:')
text = text.replace('PaymentRail.CRYPTO.value:', 'PaymentRail.CRYPTO:')

with open('backend/engines/graph_engine.py', 'w') as f:
    f.write(text)
