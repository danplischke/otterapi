from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import (
    AnyUrl,
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    PositiveFloat,
    RootModel,
    StringConstraints,
    model_validator,
)

from otterapi.openapi._lenient import LenientRefModel

# Import OpenAPI 3.1 models for upgrade functionality
from otterapi.openapi.v3_1 import v3_1 as openapi_v3_1


class Reference(
    RootModel[dict[Annotated[str, StringConstraints(pattern=r'^\$ref$')], str]]
):
    @model_validator(mode='before')
    @classmethod
    def _ignore_siblings(cls, data: Any) -> Any:
        # OpenAPI 3.0.3: properties added to a Reference Object SHALL be
        # ignored. Real-world specs often put description/nullable/x-* next to
        # $ref; without this, both branches of an `X | Reference` union fail.
        if isinstance(data, dict) and isinstance(data.get('$ref'), str):
            return {'$ref': data['$ref']}
        return data


class Contact(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    name: str | None = None
    url: str | None = None
    email: EmailStr | None = None


class License(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    name: str
    url: str | None = None


class ServerVariable(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    enum: list[str] | None = None
    default: str
    description: str | None = None


class Type(Enum):
    array = 'array'
    boolean = 'boolean'
    integer = 'integer'
    number = 'number'
    object = 'object'
    string = 'string'


class Discriminator(LenientRefModel):
    propertyName: str
    mapping: dict[str, str] | None = None


class XML(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    name: str | None = None
    namespace: AnyUrl | None = None
    prefix: str | None = None
    attribute: bool | None = False
    wrapped: bool | None = False


class Example(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    summary: str | None = None
    description: str | None = None
    value: Any | None = None
    externalValue: str | None = None


class SecurityRequirement(RootModel[dict[str, list[str]]]):
    pass


class ExternalDocumentation(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    description: str | None = None
    url: str


class ParameterLocation(Enum):
    path = 'path'
    query = 'query'
    header = 'header'
    cookie = 'cookie'


class ParameterStyle(Enum):
    matrix = 'matrix'
    label = 'label'
    simple = 'simple'
    form = 'form'
    spaceDelimited = 'spaceDelimited'
    pipeDelimited = 'pipeDelimited'
    deepObject = 'deepObject'


def _style_value(style: ParameterStyle | str | None) -> str | None:
    """Return the string value of a parameter/header style.

    The ``style`` field may be parsed either as a :class:`ParameterStyle`
    enum or as a plain ``str`` depending on the model, so normalize both.
    """
    if style is None:
        return None
    if isinstance(style, ParameterStyle):
        return style.value
    return style


class SecuritySchemeType(Enum):
    apiKey = 'apiKey'
    http = 'http'
    oauth2 = 'oauth2'
    openIdConnect = 'openIdConnect'


class PathParameter(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    in_: Literal['path'] | None = Field(None, alias='in')
    style: ParameterStyle | None = ParameterStyle.simple
    required: Literal[True]


class QueryParameter(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    in_: Literal['query'] | None = Field(None, alias='in')
    style: ParameterStyle | None = ParameterStyle.form


class HeaderParameter(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    in_: Literal['header'] | None = Field(None, alias='in')
    style: ParameterStyle | None = ParameterStyle.simple


class CookieParameter(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    in_: Literal['cookie'] | None = Field(None, alias='in')
    style: ParameterStyle | None = ParameterStyle.form


class APIKeySecurityScheme(BaseModel):
    model_config = ConfigDict(extra='allow', populate_by_name=True)

    type: SecuritySchemeType
    name: str
    in_: ParameterLocation = Field(..., alias='in')
    description: str | None = None


class HTTPSecurityScheme(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: SecuritySchemeType
    scheme: str
    bearerFormat: str | None = None
    description: str | None = None


class OpenIdConnectSecurityScheme(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: SecuritySchemeType
    openIdConnectUrl: str
    description: str | None = None


class ImplicitOAuthFlow(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    authorizationUrl: str
    refreshUrl: str | None = None
    scopes: dict[str, str]


class PasswordOAuthFlow(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    tokenUrl: str
    refreshUrl: str | None = None
    scopes: dict[str, str]


class ClientCredentialsFlow(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    tokenUrl: str
    refreshUrl: str | None = None
    scopes: dict[str, str]


class AuthorizationCodeOAuthFlow(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    authorizationUrl: str
    tokenUrl: str
    refreshUrl: str | None = None
    scopes: dict[str, str]


class Callback(RootModel[dict[str, 'PathItem | Reference']]):
    """Callback object: maps runtime expressions to PathItem objects."""

    @model_validator(mode='before')
    @classmethod
    def _drop_extensions(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {
                k: v
                for k, v in data.items()
                if not (isinstance(k, str) and k.startswith('x-'))
            }
        return data


class Info(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    title: str
    description: str | None = None
    termsOfService: str | None = None
    contact: Contact | None = None
    license: License | None = None
    version: str


class Server(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    url: str
    description: str | None = None
    variables: dict[str, ServerVariable] | None = None


class Schema(LenientRefModel):
    model_config = ConfigDict(extra='allow', populate_by_name=True)

    title: str | None = None
    multipleOf: PositiveFloat | None = None
    maximum: float | None = None
    exclusiveMaximum: bool | None = False
    minimum: float | None = None
    exclusiveMinimum: bool | None = False
    maxLength: Annotated[int, Field(ge=0)] | None = None
    minLength: Annotated[int, Field(ge=0)] | None = 0
    pattern: str | None = None
    maxItems: Annotated[int, Field(ge=0)] | None = None
    minItems: Annotated[int, Field(ge=0)] | None = 0
    uniqueItems: bool | None = False
    maxProperties: Annotated[int, Field(ge=0)] | None = None
    minProperties: Annotated[int, Field(ge=0)] | None = 0
    required: list[str] | None = Field(None, min_length=1)
    enum: list | None = Field(None, min_length=1)
    type: Type | None = None
    not_: Reference | Schema | None = Field(None, alias='not')
    allOf: list[Reference | Schema] | None = None
    oneOf: list[Reference | Schema] | None = None
    anyOf: list[Reference | Schema] | None = None
    items: Reference | Schema | None = None
    properties: dict[str, Reference | Schema] | None = None
    additionalProperties: Reference | Schema | bool | None = True
    description: str | None = None
    format: str | None = None
    default: Any | None = None
    nullable: bool | None = False
    discriminator: Discriminator | None = None
    readOnly: bool | None = False
    writeOnly: bool | None = False
    example: Any | None = None
    externalDocs: ExternalDocumentation | None = None
    deprecated: bool | None = False
    xml: XML | None = None


class Tag(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    name: str
    description: str | None = None
    externalDocs: ExternalDocumentation | None = None


class OAuthFlows(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    implicit: ImplicitOAuthFlow | None = None
    password: PasswordOAuthFlow | None = None
    clientCredentials: ClientCredentialsFlow | None = None
    authorizationCode: AuthorizationCodeOAuthFlow | None = None


class Link(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    operationId: str | None = None
    operationRef: str | None = None
    parameters: dict[str, Any] | None = None
    requestBody: Any | None = None
    description: str | None = None
    server: Server | None = None


class OAuth2SecurityScheme(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: SecuritySchemeType
    flows: OAuthFlows
    description: str | None = None


class SecurityScheme(
    RootModel[
        APIKeySecurityScheme
        | HTTPSecurityScheme
        | OAuth2SecurityScheme
        | OpenIdConnectSecurityScheme
    ]
):
    pass


class OpenAPI(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    openapi: Annotated[str, StringConstraints(pattern=r'^3\.0\.\d(-.+)?$')]
    info: Info
    externalDocs: ExternalDocumentation | None = None
    servers: list[Server] | None = None
    security: list[SecurityRequirement] | None = None
    tags: list[Tag] | None = None
    paths: Paths
    components: Components | None = None

    def upgrade(self) -> tuple[openapi_v3_1.OpenAPI, list[str]]:
        """Upgrade this OpenAPI 3.0 document to OpenAPI 3.1."""
        from otterapi.openapi.v3._upgrade import upgrade_v3_to_v3_1

        return upgrade_v3_to_v3_1(self)


class Components(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    schemas: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Schema,
        ]
        | None
    ) = None
    responses: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Response,
        ]
        | None
    ) = None
    parameters: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Parameter,
        ]
        | None
    ) = None
    examples: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Example,
        ]
        | None
    ) = None
    requestBodies: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | RequestBody,
        ]
        | None
    ) = None
    headers: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Header,
        ]
        | None
    ) = None
    securitySchemes: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | SecurityScheme,
        ]
        | None
    ) = None
    links: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Link,
        ]
        | None
    ) = None
    callbacks: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Callback,
        ]
        | None
    ) = None


class Response(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    description: str
    headers: dict[str, Header | Reference] | None = None
    content: dict[str, MediaType] | None = None
    links: dict[str, Link | Reference] | None = None


class MediaType(LenientRefModel):
    model_config = ConfigDict(extra='allow', populate_by_name=True)

    schema_: Reference | Schema | None = Field(None, alias='schema')
    example: Any | None = None
    examples: dict[str, Example | Reference] | None = None
    encoding: dict[str, Encoding] | None = None


class Header(LenientRefModel):
    model_config = ConfigDict(extra='allow', populate_by_name=True)

    description: str | None = None
    required: bool | None = False
    deprecated: bool | None = False
    allowEmptyValue: bool | None = False
    style: ParameterStyle | None = ParameterStyle.simple
    explode: bool | None = None
    allowReserved: bool | None = False
    schema_: Reference | Schema | None = Field(None, alias='schema')
    content: dict[str, MediaType] | None = None
    example: Any | None = None
    examples: dict[str, Example | Reference] | None = None


class Paths(RootModel[dict[str, 'PathItem']]):
    """Paths object containing path items and optional extensions.

    Keys should be path templates (starting with /) or extensions (starting with x-).
    """

    pass


class PathItem(LenientRefModel):
    model_config = ConfigDict(extra='allow', populate_by_name=True)

    field_ref: str | None = Field(None, alias='$ref')
    summary: str | None = None
    description: str | None = None
    get: Operation | None = None
    put: Operation | None = None
    post: Operation | None = None
    delete: Operation | None = None
    options: Operation | None = None
    head: Operation | None = None
    patch: Operation | None = None
    trace: Operation | None = None
    servers: list[Server] | None = None
    parameters: list[Parameter | Reference] | None = None


class Operation(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    tags: list[str] | None = None
    summary: str | None = None
    description: str | None = None
    externalDocs: ExternalDocumentation | None = None
    operationId: str | None = None
    parameters: list[Parameter | Reference] | None = None
    requestBody: RequestBody | Reference | None = None
    responses: Responses
    callbacks: dict[str, Callback | Reference] | None = None
    deprecated: bool | None = False
    security: list[SecurityRequirement] | None = None
    servers: list[Server] | None = None


class Responses(RootModel[dict[str, Response | Reference]]):
    """Responses object containing response definitions by HTTP status code.

    Keys are HTTP status codes (200, 400, etc.) or 'default'.
    """

    pass


class Parameter(LenientRefModel):
    model_config = ConfigDict(extra='allow', populate_by_name=True)

    name: str
    in_: str = Field(..., alias='in')
    description: str | None = None
    required: bool | None = False
    deprecated: bool | None = False
    allowEmptyValue: bool | None = False
    style: str | None = None
    explode: bool | None = None
    allowReserved: bool | None = False
    schema_: Reference | Schema | None = Field(None, alias='schema')
    content: dict[str, MediaType] | None = None
    example: Any | None = None
    examples: dict[str, Example | Reference] | None = None


class RequestBody(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    description: str | None = None
    content: dict[str, MediaType]
    required: bool | None = False


class Encoding(LenientRefModel):
    model_config = ConfigDict(extra='allow')

    contentType: str | None = None
    headers: dict[str, Header | Reference] | None = None
    style: ParameterStyle | None = None
    explode: bool | None = None
    allowReserved: bool | None = False


Schema.model_rebuild()
Callback.model_rebuild()
OpenAPI.model_rebuild()
Components.model_rebuild()
Response.model_rebuild()
MediaType.model_rebuild()
Paths.model_rebuild()
PathItem.model_rebuild()
Operation.model_rebuild()
