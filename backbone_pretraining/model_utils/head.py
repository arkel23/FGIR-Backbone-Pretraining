from torch import nn


def create_head(model, output_dim):
    model.pre_classifier = nn.Sequential(
        nn.Linear(output_dim, model.args.dim_pre_classifier),
        nn.BatchNorm1d(model.args.dim_pre_classifier),
        nn.ELU(inplace=True)
    )
    model.head1 = nn.Linear(model.args.dim_pre_classifier, model.args.num_classes)
