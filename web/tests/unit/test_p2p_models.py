from web.app.p2p.models.registry import (
    NodeStatus,
    P2PNode,
    RoundStatus,
    TrainingRound,
    UserAccount,
)


def test_create_user_account(db_session):
    user = UserAccount(
        email="user@example.com",
        username="user",
        hashed_password="hashed",
    )

    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    assert user.id is not None
    assert user.is_active is True
    assert user.is_admin is False


def test_create_p2p_node(db_session):
    user = UserAccount(
        email="owner@example.com",
        username="owner",
        hashed_password="hashed",
    )

    node = P2PNode(
        peer_id="12D3Koo...",
        owner=user,
        node_token_hash="token-hash",
        multiaddrs=["/ip4/127.0.0.1/tcp/31337"],
        hardware_specs={
            "gpu_vram_mb": 8192,
            "cpu_cores": 8,
            "ram_mb": 16384,
        },
        capabilities=["lora_training"],
    )

    db_session.add(node)
    db_session.commit()
    db_session.refresh(node)

    assert node.id is not None
    assert node.status == NodeStatus.PENDING
    assert node.owner_id == user.id
    assert node.primary_multiaddr == ("/ip4/127.0.0.1/tcp/31337")


def test_create_training_round(db_session):
    user = UserAccount(
        email="initiator@example.com",
        username="initiator",
        hashed_password="hashed",
    )

    training_round = TrainingRound(
        initiator=user,
        round_number=1,
        model_version="v1",
        base_weights_cid="bafy...",
    )

    db_session.add(training_round)
    db_session.commit()
    db_session.refresh(training_round)

    assert training_round.status == RoundStatus.INITIALIZING
    assert training_round.target_participants == 3
    assert training_round.is_terminal is False
