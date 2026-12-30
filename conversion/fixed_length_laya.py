"""Laya with a fixed input length, for the Hailo compiler: its ModernBERT encoder and the
transformer layers of its decision head.

Inputs: word_rows [1, tokens, hidden] are the word-embedding rows. The two attention biases
[1, heads, tokens, tokens] are 0 for a key a query may read and DROPPED_KEY_BIAS for any other.
Outputs, both [1, tokens, hidden]: decision_inputs, which the decision layers read, and hidden_states,
which Laya's scorer reads. With decision_inputs the decision layers can run, and be retrained, elsewhere.
"""
import torch
from torch import nn

DROPPED_KEY_BIAS = -40.0
CHOICE_QUESTION_TYPE = 0


def attention_biases(prompt_length, tokens, heads, local_window):
    """The full and the local bias. local_window is the number of tokens a query reads on each side."""
    positions = torch.arange(tokens)
    kept_key = (positions < prompt_length)[None, :].expand(tokens, tokens)
    in_window = (positions[:, None] - positions[None, :]).abs() <= local_window
    return tuple(
        torch.where(readable, 0.0, DROPPED_KEY_BIAS)[None, None].expand(1, heads, tokens, tokens)
        for readable in (kept_key, kept_key & in_window))


def dense(weight, bias=None):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    layer.weight = nn.Parameter(weight.clone())
    if bias is not None:
        layer.bias = nn.Parameter(bias.clone())
    return layer


def norm_with_bias(source):
    """The compiler expects a LayerNorm with a bias; ModernBERT's have none."""
    norm = nn.LayerNorm(source.weight.shape[0], eps=source.eps)
    norm.weight = nn.Parameter(source.weight.clone())
    if source.bias is None:
        nn.init.zeros_(norm.bias)
    else:
        norm.bias = nn.Parameter(source.bias.clone())
    return norm


def split_heads(rows, heads):
    return rows.reshape(1, rows.shape[1], heads, -1).transpose(1, 2)


def join_heads(rows):
    return rows.transpose(1, 2).reshape(1, rows.shape[2], -1)


class RotaryProjection(nn.Module):
    """A query or key projection followed by rotary positions, as two halves of every head.

    Rotary positions turn channel i of a head's first half together with channel i of its second
    half. With a dense layer for each half they need no slice and no concatenation on the chip.
    """

    def __init__(self, weight, heads, cosine, sine):
        super().__init__()
        first_half, second_half = weight.reshape(heads, -1, weight.shape[1]).chunk(2, dim=1)
        self.first_half = dense(first_half.reshape(-1, weight.shape[1]))
        self.second_half = dense(second_half.reshape(-1, weight.shape[1]))
        half_width = cosine.shape[-1] // 2
        self.register_buffer("cosine", cosine[:, :half_width].repeat(1, heads)[None])
        self.register_buffer("sine", sine[:, :half_width].repeat(1, heads)[None])

    def forward(self, states):
        first, second = self.first_half(states), self.second_half(states)
        return first * self.cosine - second * self.sine, second * self.cosine + first * self.sine


class RotaryAttention(nn.Module):
    def __init__(self, source, heads, cosine, sine):
        super().__init__()
        query, key, value = source.Wqkv.weight.chunk(3, dim=0)
        self.heads = heads
        self.query = RotaryProjection(query, heads, cosine, sine)
        self.key = RotaryProjection(key, heads, cosine, sine)
        self.value = dense(value)
        self.output = dense(source.Wo.weight)
        self.score_scale = cosine.shape[-1] ** -0.5

    def forward(self, states, bias):
        """A score is the product over a whole head, so it is the sum of the products of its halves."""
        first_query, second_query = (split_heads(half, self.heads) for half in self.query(states))
        first_key, second_key = (split_heads(half, self.heads) for half in self.key(states))
        scores = (first_query @ first_key.transpose(-2, -1) * self.score_scale
                  + second_query @ second_key.transpose(-2, -1) * self.score_scale)
        return self.output(join_heads(torch.softmax(scores + bias, dim=-1) @ split_heads(self.value(states), self.heads)))


class GatedFeedForward(nn.Module):
    def __init__(self, source):
        super().__init__()
        activated, gate = source.Wi.weight.chunk(2, dim=0)
        self.activated = dense(activated)
        self.gate = dense(gate)
        self.output = dense(source.Wo.weight)

    def forward(self, states):
        return self.output(nn.functional.gelu(self.activated(states)) * self.gate(states))


class EncoderLayer(nn.Module):
    def __init__(self, source, heads, cosine, sine):
        super().__init__()
        self.reads_local_window = source.attention_type == "sliding_attention"
        self.attention_norm = (nn.Identity() if isinstance(source.attn_norm, nn.Identity)
                               else norm_with_bias(source.attn_norm))
        self.attention = RotaryAttention(source.attn, heads, cosine, sine)
        self.feed_forward_norm = norm_with_bias(source.mlp_norm)
        self.feed_forward = GatedFeedForward(source.mlp)

    def forward(self, states, full_attention_bias, local_attention_bias):
        bias = local_attention_bias if self.reads_local_window else full_attention_bias
        states = states + self.attention(self.attention_norm(states), bias)
        return states + self.feed_forward(self.feed_forward_norm(states))


class DecisionLayer(nn.Module):
    """A torch TransformerEncoderLayer with norm_first and ReLU."""

    def __init__(self, source):
        super().__init__()
        attention = source.self_attn
        self.heads = attention.num_heads
        self.attention_norm = norm_with_bias(source.norm1)
        self.query, self.key, self.value = (
            dense(weight, bias) for weight, bias in zip(attention.in_proj_weight.chunk(3), attention.in_proj_bias.chunk(3)))
        self.output = dense(attention.out_proj.weight, attention.out_proj.bias)
        self.score_scale = attention.head_dim ** -0.5
        self.feed_forward_norm = norm_with_bias(source.norm2)
        self.expansion = dense(source.linear1.weight, source.linear1.bias)
        self.contraction = dense(source.linear2.weight, source.linear2.bias)

    def forward(self, states, full_attention_bias):
        normalized = self.attention_norm(states)
        query, key, value = (split_heads(p(normalized), self.heads) for p in (self.query, self.key, self.value))
        scores = query @ key.transpose(-2, -1) * self.score_scale
        states = states + self.output(join_heads(torch.softmax(scores + full_attention_bias, dim=-1) @ value))
        return states + self.contraction(torch.relu(self.expansion(self.feed_forward_norm(states))))


class FixedLengthLaya(nn.Module):
    """Every question gets the embedding of choice questions: the type is a constant of the graph."""

    def __init__(self, decision_model, tokens):
        super().__init__()
        encoder = decision_model.encoder
        heads = encoder.config.num_attention_heads
        self.embedding_norm = norm_with_bias(encoder.embeddings.norm)
        self.encoder_layers = nn.ModuleList()
        for layer in encoder.layers:
            cosine, sine = encoder.rotary_emb(torch.zeros(1), torch.arange(tokens)[None], layer.attention_type)
            self.encoder_layers.append(EncoderLayer(layer, heads, cosine[0], sine[0]))
        self.final_norm = norm_with_bias(encoder.final_norm)
        self.register_buffer("choice_question_row", decision_model.type_emb.weight[CHOICE_QUESTION_TYPE].clone())
        self.decision_layers = nn.ModuleList(DecisionLayer(layer) for layer in decision_model.head.layers)

    def forward(self, word_rows, full_attention_bias, local_attention_bias):
        states = self.embedding_norm(word_rows)
        for layer in self.encoder_layers:
            states = layer(states, full_attention_bias, local_attention_bias)
        decision_inputs = self.final_norm(states) + self.choice_question_row
        states = decision_inputs
        for layer in self.decision_layers:
            states = layer(states, full_attention_bias)
        return decision_inputs, states
