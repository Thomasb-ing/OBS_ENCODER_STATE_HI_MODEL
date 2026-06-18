

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class GRUBackbone(nn.Module):
    """
    Backbone séquentiel :
    entrée  [B, T, D_in]
    sortie  [B, T, D_out]
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ):
        super().__init__()

        gru_dropout = dropout if num_layers > 1 else 0.0

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=bidirectional,
        )

        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        self.output_dim = hidden_dim * (2 if bidirectional else 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor,mask=None,h0=None,debug=False) -> torch.Tensor:
        """
        x: [B, T, D]
        lengths: [B]
        mask : None (pas besoin mais doit etre la pour la géneralisation du code)
        """
        if debug:
            print('x.device:', x.device)
            print('lengths.device before cpu:', lengths.device)
            print('lengths.cpu().device:', lengths.cpu().device)
            print('gru device:', next(self.gru.parameters()).device)

        packed = pack_padded_sequence(
            x,
            lengths.detach().cpu().to(torch.int64),   # pack_padded_sequence demande explicitement lenght sur cpu askip
            batch_first=True,
            enforce_sorted=False,
        )
        if debug:
            print('packed.data.device:', packed.data.device)
        packed_out, h_n = self.gru(packed, h0)

        out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=x.size(1),
        )

        return out, h_n




# GRU POUR MAC MPS


class GRUMPSBackbone(nn.Module):
    """
    Backbone GRU compatible MPS.

    Entrée:
        x       : [B, T, D_in]
        lengths : [B]
        mask    : [B, T] ou None

    Sortie:
        out : [B, T, D_out]
        h_n : [num_layers * num_directions, B, hidden_dim]

    Particularité:
        - Sur CPU/CUDA : utilise pack_padded_sequence.
        - Sur MPS      : n'utilise pas pack_padded_sequence, car PackedSequence + MPS
                         peut provoquer des erreurs de device.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ):
        super().__init__()

        gru_dropout = dropout if num_layers > 1 else 0.0

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=bidirectional,
        )

        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = hidden_dim * (2 if bidirectional else 1)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        h0: torch.Tensor | None = None,
        debug: bool = False,
    ):
        """
        x: [B, T, D]
        lengths: [B]
        mask: [B, T]
        h0: [num_layers * num_directions, B, hidden_dim]
        """

        device = x.device

        if h0 is not None:
            h0 = h0.to(device)

        if debug:
            print("=== GRUMPSBackbone ===")
            print("x.shape:", x.shape)
            print("x.device:", x.device)
            print("gru device:", next(self.gru.parameters()).device)

            if lengths is not None:
                print("lengths.shape:", lengths.shape)
                print("lengths.device:", lengths.device)
                print("lengths min:", lengths.min().item())
                print("lengths max:", lengths.max().item())

            if mask is not None:
                print("mask.shape:", mask.shape)
                print("mask.device:", mask.device)
                print("mask sum min:", mask.sum(dim=1).min().item())
                print("mask sum max:", mask.sum(dim=1).max().item())

        # ------------------------------------------------------------
        # Cas MPS : pas de PackedSequence
        # ------------------------------------------------------------
        if device.type == "mps":
            out, h_n = self.gru(x, h0)
            return out, h_n

        # ------------------------------------------------------------
        # Cas CPU / CUDA : PackedSequence classique
        # ------------------------------------------------------------
        if lengths is None:
            if mask is None:
                raise ValueError("Either lengths or mask must be provided when not using MPS.")
            lengths = mask.sum(dim=1)

        lengths = lengths.detach().cpu().to(torch.int64)

        if (lengths <= 0).any():
            bad_idx = torch.where(lengths <= 0)[0]
            raise ValueError(
                f"Invalid sequence lengths before pack_padded_sequence. "
                f"min={lengths.min().item()}, "
                f"bad indices={bad_idx.tolist()}"
            )

        packed = pack_padded_sequence(
            x,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )

        if debug:
            print("packed.data.device:", packed.data.device)

        packed_out, h_n = self.gru(packed, h0)

        out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=x.size(1),
        )

        return out, h_n