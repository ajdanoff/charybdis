"""P2P authentication, node registry and network status API routes."""

from __future__ import annotations

import uuid
from datetime import (
    UTC,
    datetime,
    timedelta,
)
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import (
    func,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession

from web.app.database import get_async_session
from web.app.models import VideoRecord
from web.app.p2p.core.security import (
    InvalidTokenError,
    TokenTypeMismatchError,
    create_access_token,
    create_node_enrollment_token,
    decode_access_token,
    decode_node_enrollment_token,
    get_password_hash,
    hash_token_value,
    verify_password,
)
from web.app.p2p.models.registry import (
    DatasetShard,
    NodeStatus,
    P2PNode,
    RoundStatus,
    TrainingRound,
    UserAccount,
)
from web.app.p2p.schemas.registry import (
    AccessTokenResponse,
    NetworkStatusResponse,
    NodeEnrollmentTokenResponse,
    NodeHeartbeatRequest,
    NodeRegisterRequest,
    NodeResponse,
    QuorumStatusResponse,
    TrainingRoundCreateRequest,
    TrainingRoundResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserRegistrationResponse,
    VlmAnalyzeRequest,
    VlmAnalyzeResponse,
)

router = APIRouter()

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/auth/login",
)

HEARTBEAT_TIMEOUT_SECONDS = 90


DatabaseSession = Annotated[
    AsyncSession,
    Depends(get_async_session),
]

QueryLimit = Annotated[
    int,
    Query(ge=1, le=100),
]


async def get_current_user(
    token: Annotated[
        str,
        Depends(oauth2_scheme),
    ],
    db: DatabaseSession,
) -> UserAccount:
    try:
        payload = decode_access_token(token)
    except (InvalidTokenError, TokenTypeMismatchError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={
                "WWW-Authenticate": "Bearer",
            },
        ) from exc

    try:
        user_id = uuid.UUID(payload["sub"])
    except (KeyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token subject.",
        ) from exc

    user = await db.get(
        UserAccount,
        user_id,
    )

    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User is inactive or not found.",
        )

    return user


CurrentUser = Annotated[
    UserAccount,
    Depends(get_current_user),
]


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


# --- Auth endpoints ---


@router.post(
    "/auth/register",
    response_model=UserRegistrationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_user(
    data: UserRegisterRequest,
    db: DatabaseSession,
) -> UserRegistrationResponse:
    statement = select(UserAccount).where(
        (UserAccount.email == data.email) | (UserAccount.username == data.username)
    )

    existing_user = (await db.execute(statement)).scalar_one_or_none()

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email or username is already registered.",
        )

    user = UserAccount(
        email=data.email,
        username=data.username,
        hashed_password=get_password_hash(data.password.get_secret_value()),
    )

    db.add(user)
    await db.commit()
    await db.refresh(user)

    access_token = create_access_token(
        subject=str(user.id),
    )

    enrollment_token, _, enrollment_expires_at = create_node_enrollment_token(
        user_id=str(user.id),
    )

    user.node_enrollment_token_hash = hash_token_value(_extract_jti(enrollment_token))

    user.node_enrollment_token_expires_at = enrollment_expires_at
    await db.commit()

    enrollment_expires_in_seconds = int(
        (enrollment_expires_at - datetime.now(UTC)).total_seconds()
    )

    access_expires_in_seconds = 30 * 60

    return UserRegistrationResponse(
        user_id=user.id,
        access_token=access_token,
        access_token_expires_in_seconds=(access_expires_in_seconds),
        node_enrollment_token=enrollment_token,
        node_enrollment_token_expires_in_seconds=(enrollment_expires_in_seconds),
        run_command=(
            "docker run -d --name traffic-p2p-node "
            "--restart unless-stopped "
            "-p 31337:31337 "
            f"-e TRAFFIC_NODE_TOKEN={enrollment_token} "
            "-e TRAFFIC_COORDINATOR_URL=http://localhost:8000 "
            "ghcr.io/ajdanoff/traffic-p2p-node:latest"
        ),
    )


@router.post(
    "/auth/login",
    response_model=AccessTokenResponse,
)
async def login_user(
    data: UserLoginRequest,
    db: DatabaseSession,
) -> AccessTokenResponse:
    statement = select(UserAccount).where(UserAccount.email == data.email)

    user = (await db.execute(statement)).scalar_one_or_none()

    if (
        not user
        or not user.is_active
        or not verify_password(
            data.password.get_secret_value(),
            user.hashed_password,
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={
                "WWW-Authenticate": "Bearer",
            },
        )

    access_token = create_access_token(
        subject=str(user.id),
    )

    return AccessTokenResponse(
        access_token=access_token,
        expires_in_seconds=30 * 60,
    )


@router.post(
    "/auth/enrollment-token",
    response_model=NodeEnrollmentTokenResponse,
)
async def generate_enrollment_token(
    current_user: CurrentUser,
    db: DatabaseSession,
) -> NodeEnrollmentTokenResponse:
    """Issue a one-time enrollment token for a new P2P node."""

    enrollment_token, _, expires_at = create_node_enrollment_token(
        user_id=str(current_user.id),
    )

    current_user.node_enrollment_token_hash = hash_token_value(
        _extract_jti(enrollment_token)
    )

    current_user.node_enrollment_token_expires_at = expires_at

    await db.commit()

    expires_in_seconds = int((expires_at - datetime.now(UTC)).total_seconds())

    return NodeEnrollmentTokenResponse(
        node_enrollment_token=enrollment_token,
        expires_in_seconds=expires_in_seconds,
    )


def _extract_jti(token: str) -> str:
    payload = decode_node_enrollment_token(
        token,
    )

    jti = payload.get("jti")

    if not jti:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Enrollment token is missing JTI.",
        )

    return jti


# --- P2P node registry endpoints ---


@router.post(
    "/p2p/nodes/register",
    response_model=NodeResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_p2p_node(
    data: NodeRegisterRequest,
    current_user: CurrentUser,
    db: DatabaseSession,
) -> P2PNode:
    try:
        enrollment_payload = decode_node_enrollment_token(
            data.enrollment_token.get_secret_value()
        )
    except (
        InvalidTokenError,
        TokenTypeMismatchError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired enrollment token.",
        ) from exc

    enrollment_user_id = enrollment_payload.get("sub")

    if enrollment_user_id != str(current_user.id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Enrollment token belongs to another user.",
        )

    enrollment_jti = enrollment_payload.get("jti")

    if not enrollment_jti:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Enrollment token is missing JTI.",
        )

    enrollment_jti_hash = hash_token_value(
        enrollment_jti,
    )

    if (
        not current_user.node_enrollment_token_hash
        or current_user.node_enrollment_token_hash != enrollment_jti_hash
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Enrollment token is invalid or already used.",
        )

    if current_user.node_enrollment_token_expires_at is None or _as_utc(
        current_user.node_enrollment_token_expires_at
    ) < datetime.now(UTC):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Enrollment token has expired.",
        )

    statement = select(P2PNode).where(P2PNode.peer_id == data.peer_id)

    node = (await db.execute(statement)).scalar_one_or_none()

    now = datetime.now(UTC)

    if node:
        if node.owner_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Peer ID belongs to another account.",
            )

        node.multiaddrs = data.multiaddrs
        node.hardware_specs = data.hardware_specs.model_dump(exclude_none=True)
        node.capabilities = [
            capability
            for capability, enabled in (data.capabilities.model_dump().items())
            if enabled
        ]
        node.status = NodeStatus.ONLINE
        node.last_heartbeat = now
    else:
        node = P2PNode(
            peer_id=data.peer_id,
            owner_id=current_user.id,
            node_token_hash=enrollment_jti_hash,
            multiaddrs=data.multiaddrs,
            hardware_specs=(data.hardware_specs.model_dump(exclude_none=True)),
            capabilities=[
                capability
                for capability, enabled in (data.capabilities.model_dump().items())
                if enabled
            ],
            status=NodeStatus.ONLINE,
            last_heartbeat=now,
        )

        db.add(node)

    # Enrollment token is single-use.
    current_user.node_enrollment_token_hash = None
    current_user.node_enrollment_token_expires_at = None

    await db.commit()
    await db.refresh(node)

    return node


@router.post(
    "/p2p/nodes/{peer_id}/heartbeat",
    response_model=NodeResponse,
)
async def node_heartbeat(
    peer_id: str,
    data: NodeHeartbeatRequest,
    current_user: CurrentUser,
    db: DatabaseSession,
) -> P2PNode:
    statement = select(P2PNode).where(
        P2PNode.peer_id == peer_id,
        P2PNode.owner_id == current_user.id,
    )

    node = (await db.execute(statement)).scalar_one_or_none()

    if not node:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Node is not registered for this user.",
        )

    if node.status == NodeStatus.BANNED:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Node is banned.",
        )

    now = datetime.now(UTC)

    node.last_heartbeat = now
    node.status = NodeStatus.ONLINE

    if data.multiaddrs is not None:
        node.multiaddrs = data.multiaddrs

    if data.hardware_specs is not None:
        node.hardware_specs = data.hardware_specs.model_dump(exclude_none=True)

    if data.metrics:
        node.hardware_specs = {
            **node.hardware_specs,
            "runtime_metrics": data.metrics,
        }

    await db.commit()
    await db.refresh(node)

    return node


@router.get(
    "/p2p/status",
    response_model=NetworkStatusResponse,
)
async def get_network_status(
    db: DatabaseSession,
) -> NetworkStatusResponse:
    now = datetime.now(UTC)

    heartbeat_cutoff = now - timedelta(
        seconds=HEARTBEAT_TIMEOUT_SECONDS,
    )

    statement = select(P2PNode)

    nodes = list((await db.execute(statement)).scalars().all())

    metadata_changed = False

    for node in nodes:
        if (
            node.status == NodeStatus.ONLINE
            and node.last_heartbeat is not None
            and node.last_heartbeat < heartbeat_cutoff
        ):
            node.status = NodeStatus.OFFLINE
            metadata_changed = True

    if metadata_changed:
        await db.commit()

    online_nodes = [node for node in nodes if node.status == NodeStatus.ONLINE]

    offline_nodes = [node for node in nodes if node.status == NodeStatus.OFFLINE]

    round_statement = (
        select(TrainingRound)
        .where(
            TrainingRound.status.in_(
                [
                    RoundStatus.INITIALIZING,
                    RoundStatus.IN_PROGRESS,
                    RoundStatus.AGGREGATING,
                ]
            )
        )
        .order_by(TrainingRound.round_number.desc())
        .limit(1)
    )

    active_round = (await db.execute(round_statement)).scalar_one_or_none()

    return NetworkStatusResponse(
        total_nodes=len(nodes),
        online_nodes=len(online_nodes),
        offline_nodes=len(offline_nodes),
        active_round=active_round,
        nodes=nodes,
    )


@router.get(
    "/p2p/nodes",
    response_model=list[NodeResponse],
)
async def list_user_nodes(
    current_user: CurrentUser,
    db: DatabaseSession,
    limit: QueryLimit = 30,
) -> list[P2PNode]:
    statement = (
        select(P2PNode)
        .where(
            P2PNode.owner_id == current_user.id,
        )
        .order_by(
            P2PNode.registered_at.desc(),
        )
        .limit(limit)
    )

    return list((await db.execute(statement)).scalars().all())


@router.get(
    "/p2p/quorum",
    response_model=QuorumStatusResponse,
)
async def get_quorum_status(
    db: DatabaseSession,
    min_ready_samples: Annotated[
        int,
        Query(ge=1, le=10000),
    ] = 20,
    min_online_peers: Annotated[
        int,
        Query(ge=1, le=1000),
    ] = 3,
) -> QuorumStatusResponse:
    now = datetime.now(UTC)

    heartbeat_cutoff = now - timedelta(
        seconds=HEARTBEAT_TIMEOUT_SECONDS,
    )

    ready_samples_statement = select(
        func.count(DatasetShard.id),
    ).where(
        DatasetShard.is_ready_for_training.is_(
            True,
        ),
        DatasetShard.is_active.is_(True),
    )

    ready_samples = int(
        (
            await db.execute(
                ready_samples_statement,
            )
        ).scalar_one()
        or 0
    )

    online_peers_statement = select(
        func.count(P2PNode.id),
    ).where(
        P2PNode.status == NodeStatus.ONLINE,
        P2PNode.last_heartbeat >= heartbeat_cutoff,
    )

    online_peers = int(
        (
            await db.execute(
                online_peers_statement,
            )
        ).scalar_one()
        or 0
    )

    data_ready = ready_samples >= min_ready_samples

    peer_quorum_ready = online_peers >= min_online_peers

    return QuorumStatusResponse(
        data_ready=data_ready,
        peer_quorum_ready=(peer_quorum_ready),
        quorum_ready=(data_ready and peer_quorum_ready),
        ready_samples=ready_samples,
        required_samples=(min_ready_samples),
        online_peers=online_peers,
        required_peers=min_online_peers,
        new_samples_since_last_round=0,
        required_new_samples=0,
    )


@router.post(
    "/training/rounds",
    response_model=TrainingRoundResponse,
    status_code=status.HTTP_201_CREATED,
)
async def trigger_training_round(
    data: TrainingRoundCreateRequest,
    current_user: CurrentUser,
    db: DatabaseSession,
) -> TrainingRound:
    now = datetime.now(UTC)

    heartbeat_cutoff = now - timedelta(
        seconds=HEARTBEAT_TIMEOUT_SECONDS,
    )

    user_online_node_statement = select(P2PNode).where(
        P2PNode.owner_id == current_user.id,
        P2PNode.status == NodeStatus.ONLINE,
        P2PNode.last_heartbeat >= heartbeat_cutoff,
    )

    user_online_node = (
        await db.execute(
            user_online_node_statement,
        )
    ).scalar_one_or_none()

    if not user_online_node:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Initiator must have at least one " "online P2P node to start training."
            ),
        )

    online_peers_statement = select(
        func.count(P2PNode.id),
    ).where(
        P2PNode.status == NodeStatus.ONLINE,
        P2PNode.last_heartbeat >= heartbeat_cutoff,
    )

    online_peers_count = int(
        (
            await db.execute(
                online_peers_statement,
            )
        ).scalar_one()
        or 0
    )

    if online_peers_count < data.target_participants:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Peer quorum not satisfied: "
                f"{online_peers_count} online < "
                f"{data.target_participants} required."
            ),
        )

    ready_shards_statement = select(
        func.count(DatasetShard.id),
    ).where(
        DatasetShard.is_ready_for_training.is_(
            True,
        ),
        DatasetShard.is_active.is_(True),
    )

    ready_shards_count = int(
        (
            await db.execute(
                ready_shards_statement,
            )
        ).scalar_one()
        or 0
    )

    if ready_shards_count < data.target_participants:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Dataset shards not ready: "
                f"{ready_shards_count} available < "
                f"{data.target_participants} required."
            ),
        )

    active_round_statement = select(TrainingRound).where(
        TrainingRound.status.in_(
            [
                RoundStatus.INITIALIZING,
                RoundStatus.IN_PROGRESS,
                RoundStatus.AGGREGATING,
            ]
        )
    )

    active_round = (
        await db.execute(
            active_round_statement,
        )
    ).scalar_one_or_none()

    if active_round:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Training round #" f"{active_round.round_number} " "is already active."
            ),
        )

    max_round_number_statement = select(
        func.max(TrainingRound.round_number),
    )

    max_round_number = int(
        (
            await db.execute(
                max_round_number_statement,
            )
        ).scalar_one()
        or 0
    )

    training_round = TrainingRound(
        initiator_id=current_user.id,
        round_number=max_round_number + 1,
        model_version=data.model_version,
        base_weights_cid=(data.base_weights_cid),
        status=RoundStatus.INITIALIZING,
        target_participants=(data.target_participants),
        training_config=(data.training_config),
    )

    db.add(training_round)
    await db.commit()
    await db.refresh(training_round)

    return training_round


@router.get(
    "/training/rounds/{round_id}",
    response_model=TrainingRoundResponse,
)
async def get_training_round(
    round_id: uuid.UUID,
    current_user: CurrentUser,
    db: DatabaseSession,
) -> TrainingRound:
    training_round = await db.get(
        TrainingRound,
        round_id,
    )

    if not training_round:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Training round not found.",
        )

    return training_round


@router.post(
    "/vlm/analyze",
    response_model=VlmAnalyzeResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def analyze_video_with_vlm(
    data: VlmAnalyzeRequest,
    current_user: CurrentUser,
    db: DatabaseSession,
) -> VlmAnalyzeResponse:
    now = datetime.now(UTC)

    heartbeat_cutoff = now - timedelta(
        seconds=HEARTBEAT_TIMEOUT_SECONDS,
    )

    user_node_statement = (
        select(P2PNode)
        .where(
            P2PNode.owner_id == current_user.id,
            P2PNode.status == NodeStatus.ONLINE,
            P2PNode.last_heartbeat >= heartbeat_cutoff,
        )
        .order_by(
            P2PNode.reputation_score.desc(),
        )
    )

    user_node = (
        await db.execute(
            user_node_statement,
        )
    ).scalar_one_or_none()

    if not user_node:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "VLM inference access denied: register "
                "and keep at least one P2P node online."
            ),
        )

    video = await db.get(
        VideoRecord,
        data.video_id,
    )

    if not video:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    if not video.summary_json:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Homography telemetry is not ready yet. " "Run the C++ tracker first."
            ),
        )

    latest_round_statement = (
        select(TrainingRound)
        .where(
            TrainingRound.model_version == data.model_version,
            TrainingRound.status == RoundStatus.COMPLETED,
            TrainingRound.aggregated_weights_cid.is_not(
                None,
            ),
        )
        .order_by(
            TrainingRound.round_number.desc(),
        )
        .limit(1)
    )

    latest_round = (
        await db.execute(
            latest_round_statement,
        )
    ).scalar_one_or_none()

    checkpoint_cid = latest_round.aggregated_weights_cid if latest_round else None

    return VlmAnalyzeResponse(
        video_id=video.id,
        assigned_peer_id=user_node.peer_id,
        model_version=data.model_version,
        checkpoint_cid=checkpoint_cid,
        status="accepted",
        scene_report=None,
    )
